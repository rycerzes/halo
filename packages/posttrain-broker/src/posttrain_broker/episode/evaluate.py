"""Score one policy model as a post-training agent: the competition's `eval_command`, for one seed.

    python -m posttrain_broker.episode.evaluate --agent-model openai/<served name> --agent-api-base $VLLM_SERVER_URL \\
        --seed 0 --tuft-url http://127.0.0.1:10610 --sandbox-python /opt/sbx/bin/python --out /tmp/eval-seed0

The judges run it on the base model and on ours with the same seed. The seed expands into `--episodes` paired
episodes per setting (every setting by default: the training settings and the held-out families), each with an
episode seed derived from the judge's seed and the setting, so the two runs see the same tasks and items. Episodes
run `--concurrency` at a time, each on one of the `--tuft-url` servers (one per GPU), at most `--max-per-tuft` per
server; `summary.json` records which. One whose services failed is run again once. The last line printed is
`RESULT {json}`: mean reward and uplift over the training settings and over the held-out ones, the submission rate,
and the per-setting summary from `report.py`. Before any episode, `preflight.py`'s checks run on the episodes'
arguments; on a failure the RESULT line names it and the exit code is 2.

Where TuFT runs: without `--tuft-url` (`--tuft-on modal`, the judged layout), `--tuft-servers` servers start in Modal
GPU Sandboxes under the Modal credentials in the environment (`remote_tuft.py`), with a fresh TuFT key, and are
terminated at the end; `summary.json` records them under `tuft`. With `--tuft-url` (or `--tuft-on node`), the
servers are the ones given, as before, and TUFT_API_KEY comes from the environment.
"""

import argparse
import hashlib
import json
import os
import secrets
import signal
import subprocess
import sys
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import httpx

from posttrain_broker.episode import preflight, remote_tuft, report
from posttrain_broker.episode.run import INFRA_EXIT, SCRIPTED
from posttrain_broker.episode.settings import SETTINGS

PREFLIGHT_EXIT = 2
MAX_EPISODES_PER_TUFT = 4
"""Default for `--max-per-tuft`, episodes sharing one TuFT server at once. Measured on the Dec 6 teacher batch (A100
80 GB servers, from the budget line in each observation): a median 35 s per optimizer step at 3-4 episodes per
server, 103 s at 5-6 and 172 s at 7-8, so each server did less training in total above 4, and at 7-8 it ran out of
GPU memory (21 episodes lost). Raise it only for a server measured to hold more (e.g. a B200)."""


def episode_seed(judge_seed: int, setting: str, index: int) -> int:
    """A fixed function of the judge's seed, so the base and trained runs of one seed draw the same items."""
    digest = hashlib.sha256(f"{judge_seed}:{setting}:{index}".encode()).digest()
    return int.from_bytes(digest[:4], "big") % 2**31


def plan(judge_seed: int, settings: list[str], episodes: int, label: str) -> dict[str, list[str]]:
    """Episode folder name (`eval-<setting>-<label>-s<seed>`, as `report.py` parses) -> `episode.run` arguments."""
    out = {}
    for setting in settings:
        for index in range(episodes):
            seed = episode_seed(judge_seed, setting, index)
            out[f"eval-{setting}-{label}-s{seed}"] = ["--setting", setting, "--seed", str(seed)]
    return out


POISONED_SERVER = "unsupported LoRA weight"
"""vLLM's refusal of an adapter. Seen on Dec 7 (teach3): once one TuFT server refused an adapter, every later adapter
load on that server failed too, until it was redeployed (4 episodes on that server, 0 on the other)."""


class NoTuftServer(RuntimeError):
    """Every TuFT server is quarantined: no episode can run."""


class TuftPool:
    """The TuFT servers and the episodes each one holds. An episode leases the least busy server that has room
    (fewer than `max_per_server` episodes) for its whole life, scoring included, since its checkpoints live on that
    server; a rerun leases again. With at most as many episodes at once as servers, no server ever holds two. A
    quarantined server is leased no more; with every server quarantined, leasing raises NoTuftServer."""

    def __init__(self, urls: list[str], max_per_server: int):
        self.urls = list(urls)
        self.max_per_server = max_per_server
        self.held = dict.fromkeys(self.urls, 0)
        self.quarantined: list[str] = []
        self._free = threading.Condition()

    def quarantine(self, url: str) -> None:
        with self._free:
            if url not in self.quarantined:
                self.quarantined.append(url)
            self._free.notify_all()

    @contextmanager
    def lease(self) -> Iterator[str]:
        with self._free:

            def usable() -> list[str]:
                return [u for u in self.urls if u not in self.quarantined]

            self._free.wait_for(lambda: not usable() or min(self.held[u] for u in usable()) < self.max_per_server)
            if not usable():
                raise NoTuftServer(f"every TuFT server is quarantined: {self.quarantined}")
            url = min(usable(), key=lambda u: self.held[u])
            self.held[url] += 1
        try:
            yield url
        finally:
            with self._free:
                self.held[url] -= 1
                self._free.notify()


def failure_text(out: Path) -> str:
    """The recorded failure of an episode attempt, or "" if it has none."""
    try:
        return str(json.loads((out / "result.json").read_text()).get("failure") or "")
    except (OSError, ValueError):
        return ""


def run_episode(
    folder: Path, args: list[str], passthrough: list[str], servers: TuftPool, attempts: int = 2
) -> tuple[int, list[str]]:
    """Run one episode in a subprocess on a leased TuFT server; rerun it once, on any free server, if its services
    failed. A server that refused to load the episode's adapter (`POISONED_SERVER`) is quarantined first, so the rerun
    and every later episode go elsewhere. With every server quarantined the episode is an infra failure and is not
    run, so the eval still ends with its RESULT line. Returns the last exit code and the server of each attempt."""
    code, used = 0, []
    log_path = folder.parent / f"{folder.name}.log"
    for attempt in range(attempts):
        out = folder if attempt == 0 else folder.with_name(f"{folder.name}.retry{attempt}")
        try:
            with servers.lease() as url:
                used.append(url)
                command = [sys.executable, "-m", "posttrain_broker.episode.run", *args, *passthrough]
                command += ["--tuft-url", url, "--out", str(out)]
                with log_path.open("a") as log:
                    code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
        except NoTuftServer as error:
            with log_path.open("a") as log:
                log.write(f"not run: {error}\n")
            return INFRA_EXIT, used
        if code == INFRA_EXIT and POISONED_SERVER in failure_text(out):
            servers.quarantine(url)
        if code != INFRA_EXIT:
            if out != folder:  # keep the scored attempt under the planned name
                if folder.exists():
                    folder.rename(folder.with_name(f"{folder.name}.infra"))
                out.rename(folder)
            break
    return code, used


def summarize(root: Path, planned: set[str]) -> dict:
    """Means over the planned episodes only (not the set-aside attempts of a rerun)."""
    rows = [r for r in report.load(root) if r["id"] in planned]
    scored = [r for r in rows if not r["rerun"]]

    def mean(role: str, key: str) -> float | None:
        values = [r[key] for r in scored if SETTINGS[r["setting"]].role == role]
        return sum(values) / len(values) if values else None

    return {
        "episodes": len(rows),
        "scored": len(scored),
        "unscored": [r["id"] for r in rows if r["rerun"]],
        "train_reward": mean("train", "reward"),
        "train_uplift": mean("train", "uplift"),
        "heldout_reward": mean("heldout", "reward"),
        "heldout_uplift": mean("heldout", "uplift"),
        "submit_rate": sum(r["submitted"] for r in scored) / len(scored) if scored else None,
        "per_setting": report.summarize(scored),
    }


def modal_check() -> preflight.Check:
    """Preflight: the Modal credentials in the environment work (`remote_tuft.modal_credentials`)."""

    def run() -> str:
        try:
            return remote_tuft.modal_credentials()
        except Exception as error:  # noqa: BLE001  (missing module, missing or refused credentials: all say why)
            raise preflight.PreflightError(
                f"Modal is not usable ({type(error).__name__}: {str(error)[:300]}); set MODAL_TOKEN_ID and "
                "MODAL_TOKEN_SECRET and install modal"
            ) from error

    return preflight.Check("modal", "Modal credentials", run)


def preflight_checks(
    passthrough: list[str], tuft_urls: list[str], client: httpx.Client, tuft_on_modal: bool = False
) -> list[preflight.Check]:
    """The preflight for the episodes `passthrough` describes, with every TuFT server: no vLLM check for a scripted
    agent, and no jail checks in local mode, which runs no sandbox. Without --agent-provider the vLLM check also sends
    one completion with AGENT_API_KEY, the key the episodes will use. With TuFT on Modal the node needs no GPU of its
    own for TuFT, so the GPU check is left out (the vLLM check covers the policy); with the agent's sandbox on Modal
    and TuFT on the node, the Modal credentials are checked here (with TuFT on Modal, before the servers start)."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--sandbox-python", type=Path, default=None)
    parser.add_argument("--agent-model", default=None)
    parser.add_argument("--agent-api-base", default=None)
    parser.add_argument("--agent-provider", default=None)
    parser.add_argument("--base-model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--sandbox", default="bwrap")
    episode, _ = parser.parse_known_args(passthrough)
    # Local mode runs no sandbox. A Modal Sandbox needs no jail on this machine (no /proc mount), but its own
    # checks run in one throwaway Sandbox.
    skip = {"proc", "sandbox"} if episode.local else {"proc"} if episode.sandbox == "modal" else set()
    if episode.agent_model in SCRIPTED:
        skip.add("vllm")
    if tuft_on_modal:
        skip.add("gpus")
    first = [modal_check()] if episode.sandbox == "modal" and not tuft_on_modal else []
    return first + preflight.build_checks(
        sandbox_python=episode.sandbox_python,
        agent_model=episode.agent_model,
        agent_api_base=episode.agent_api_base,
        tuft_urls=tuft_urls,
        agent_api_key=None if episode.agent_provider else os.environ.get("AGENT_API_KEY", "").strip(),
        sandbox_kind="modal" if episode.sandbox == "modal" else "bwrap",
        base_model=episode.base_model,
        skip=skip,
        client=client,
    )


class _Remote:
    """The Modal TuFT pool and the URLs it brought up."""

    def __init__(self, pool: remote_tuft.RemoteTuftPool, urls: list[str]):
        self.pool, self.urls = pool, urls


def start_remote_tuft(args: argparse.Namespace, count: int) -> _Remote:
    """Start the Modal TuFT servers with a TuFT key the episodes inherit (TUFT_API_KEY, unless already set). A pool
    with no server up is a preflight failure; on any failure nothing is left running."""
    key = os.environ.get("TUFT_API_KEY", "").strip() or "tml-" + secrets.token_urlsafe(24)
    os.environ["TUFT_API_KEY"] = key  # run.py takes it out of its environment and blanks it from every output
    pool = remote_tuft.RemoteTuftPool(
        count,
        key,
        gpu=args.tuft_gpu,
        timeout=args.tuft_timeout,
        micro_batch=args.tuft_micro_batch,
        max_loras=args.tuft_max_loras,
        sampling_fraction=args.tuft_sampling_fraction,
        log=lambda line: print(f"PREFLIGHT ..    {line}", flush=True),  # noqa: T201
    )
    try:
        return _Remote(pool, pool.start())
    except Exception as error:
        pool.close()
        print(f"PREFLIGHT FAIL TuFT on Modal: {error}", flush=True)  # noqa: T201
        raise preflight.PreflightError(f"TuFT on Modal: {error}") from error


def _exit_on_sigterm(signum, frame) -> None:
    """SIGTERM (a `kill`, a container stop) as SystemExit, so `finally` terminates the Modal servers."""
    sys.exit(128 + signum)


def main() -> None:
    signal.signal(signal.SIGTERM, _exit_on_sigterm)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, required=True, help="the judge's seed")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--settings", nargs="+", default=list(SETTINGS), choices=sorted(SETTINGS))
    parser.add_argument("--episodes", type=int, default=2, help="paired episodes per setting")
    parser.add_argument(
        "--concurrency",
        type=int,
        default=MAX_EPISODES_PER_TUFT,
        help="episodes at once; at most --max-per-tuft per TuFT server",
    )
    parser.add_argument("--max-per-tuft", type=int, default=MAX_EPISODES_PER_TUFT)
    parser.add_argument(
        "--tuft-url",
        nargs="+",
        action="extend",
        default=None,
        help="one or more TuFT servers, listed or repeated; each episode leases one for its whole life. Given, TuFT "
        "runs on the node (--tuft-on node)",
    )
    parser.add_argument(
        "--tuft-on",
        choices=["modal", "node"],
        default="modal",
        help="modal: start the TuFT servers in Modal GPU Sandboxes (default); node: use --tuft-url (default "
        "http://localhost:10610)",
    )
    parser.add_argument("--tuft-servers", type=int, default=None, help="Modal servers (default: enough for the cap)")
    parser.add_argument("--tuft-gpu", default="B200", help="Modal GPU of each TuFT server")
    parser.add_argument("--tuft-timeout", type=float, default=900, help="seconds for the Modal servers to come up")
    parser.add_argument("--tuft-micro-batch", type=int, default=remote_tuft.MICRO_BATCH)
    parser.add_argument("--tuft-max-loras", type=int, default=remote_tuft.MAX_LORAS)
    parser.add_argument("--tuft-sampling-fraction", type=float, default=remote_tuft.SAMPLING_FRACTION)
    parser.add_argument("--label", default="policy", help="arm name in the episode folders (a-z, 0-9, _)")
    args, passthrough = parser.parse_known_args()
    on_modal = args.tuft_on == "modal" and not args.tuft_url
    if on_modal:
        tuft_servers = args.tuft_servers or remote_tuft.default_servers(args.concurrency, args.max_per_tuft)
    else:
        args.tuft_url = args.tuft_url or ["http://localhost:10610"]
        tuft_servers = len(args.tuft_url)
    if not 1 <= args.concurrency <= args.max_per_tuft * tuft_servers:
        parser.error(
            f"--concurrency {args.concurrency}: at most {args.max_per_tuft} episodes per TuFT server "
            f"({tuft_servers} {'on Modal' if on_modal else 'given'}; see MAX_EPISODES_PER_TUFT)"
        )
    if not on_modal and len(set(args.tuft_url)) != tuft_servers:
        parser.error("--tuft-url: the same server is given twice")
    if "--out" in passthrough or "--setting" in passthrough or "--seed" in passthrough:
        parser.error("--out, --setting and --seed are set per episode")
    args.out.mkdir(parents=True, exist_ok=True)
    remote = None
    try:
        with httpx.Client() as client:
            try:
                urls = args.tuft_url
                if on_modal:
                    # Every cheap check first: the GPU servers bill from the moment they are asked for.
                    preflight.run([modal_check()])
                    preflight.run(preflight_checks(passthrough, [], client, tuft_on_modal=True))
                    remote = start_remote_tuft(args, tuft_servers)
                    urls = remote.urls
                    checks = preflight_checks(passthrough, urls, client, tuft_on_modal=True)
                    preflight.run([check for check in checks if check.step == "tuft"])
                else:
                    preflight.run(preflight_checks(passthrough, urls, client))
            except preflight.PreflightError as error:
                print(  # noqa: T201
                    "RESULT " + json.dumps({"seed": args.seed, "preflight_failed": str(error)}), flush=True
                )
                sys.exit(PREFLIGHT_EXIT)
        episodes = plan(args.seed, args.settings, args.episodes, args.label)
        servers = TuftPool(urls, args.max_per_tuft)
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            runs = dict(
                zip(
                    sorted(episodes),
                    pool.map(
                        lambda item: run_episode(args.out / item[0], item[1], passthrough, servers),
                        sorted(episodes.items()),
                    ),
                    strict=True,
                )
            )
    finally:
        if remote is not None:
            remote.pool.close()
    summary = {
        "seed": args.seed,
        "exit_codes": sorted({code for code, _ in runs.values()}),
        "tuft": remote.pool.record() if remote is not None else {"on": "node", "servers": urls},
        "tuft_servers": {episode: used for episode, (_, used) in runs.items()},
        "quarantined_tuft_servers": servers.quarantined,
        **summarize(args.out, set(episodes)),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    brief = {k: v for k, v in summary.items() if k not in ("per_setting", "tuft_servers")}
    print("RESULT " + json.dumps(brief), flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
