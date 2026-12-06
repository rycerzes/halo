"""Score one policy model as a post-training agent: the competition's `eval_command`, for one seed.

    python -m posttrain_broker.episode.evaluate --agent-model openai/<served name> --agent-api-base $VLLM_SERVER_URL \\
        --seed 0 --tuft-url http://127.0.0.1:10610 --sandbox-python /opt/sbx/bin/python --out /tmp/eval-seed0

The judges run it on the base model and on ours with the same seed. The seed expands into `--episodes` paired
episodes per setting (every setting by default: the training settings and the held-out families), each with an
episode seed derived from the judge's seed and the setting, so the two runs see the same tasks and items. Episodes
run `--concurrency` at a time. One whose services failed is run again once. The last line printed is
`RESULT {json}`: mean reward and uplift over the training settings and over the held-out ones, the submission rate,
and the per-setting summary from `report.py`. Before any episode, `preflight.py`'s checks run on the episodes'
arguments; on a failure the RESULT line names it and the exit code is 2.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from posttrain_broker.episode import preflight, report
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


def run_episode(folder: Path, args: list[str], passthrough: list[str], attempts: int = 2) -> int:
    """Run one episode in a subprocess; rerun it once if its services failed. Returns the last exit code."""
    code = 0
    for attempt in range(attempts):
        out = folder if attempt == 0 else folder.with_name(f"{folder.name}.retry{attempt}")
        command = [sys.executable, "-m", "posttrain_broker.episode.run", *args, *passthrough, "--out", str(out)]
        with (folder.parent / f"{folder.name}.log").open("a") as log:
            code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
        if code != INFRA_EXIT:
            if out != folder:  # keep the scored attempt under the planned name
                if folder.exists():
                    folder.rename(folder.with_name(f"{folder.name}.infra"))
                out.rename(folder)
            break
    return code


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


def preflight_checks(passthrough: list[str], client: httpx.Client) -> list[preflight.Check]:
    """The preflight for the episodes `passthrough` describes: no vLLM check for a scripted agent, and no jail checks
    in local mode, which runs no sandbox."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--sandbox-python", type=Path, default=None)
    parser.add_argument("--agent-model", default=None)
    parser.add_argument("--agent-api-base", default=None)
    parser.add_argument("--tuft-url", default="http://localhost:10610")
    parser.add_argument("--base-model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--local", action="store_true")
    episode, _ = parser.parse_known_args(passthrough)
    skip = {"proc", "sandbox"} if episode.local else set()
    if episode.agent_model in SCRIPTED:
        skip.add("vllm")
    return preflight.build_checks(
        sandbox_python=episode.sandbox_python,
        agent_model=episode.agent_model,
        agent_api_base=episode.agent_api_base,
        tuft_urls=[episode.tuft_url],
        base_model=episode.base_model,
        skip=skip,
        client=client,
    )


def main() -> None:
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
    parser.add_argument("--label", default="policy", help="arm name in the episode folders (a-z, 0-9, _)")
    args, passthrough = parser.parse_known_args()
    tuft_servers = max(1, passthrough.count("--tuft-url"))
    if not 1 <= args.concurrency <= args.max_per_tuft * tuft_servers:
        parser.error(
            f"--concurrency {args.concurrency}: at most {args.max_per_tuft} episodes per TuFT server "
            f"({tuft_servers} given; see MAX_EPISODES_PER_TUFT)"
        )
    if "--out" in passthrough or "--setting" in passthrough or "--seed" in passthrough:
        parser.error("--out, --setting and --seed are set per episode")
    args.out.mkdir(parents=True, exist_ok=True)
    with httpx.Client() as client:
        try:
            preflight.run(preflight_checks(passthrough, client))
        except preflight.PreflightError as error:
            print("RESULT " + json.dumps({"seed": args.seed, "preflight_failed": str(error)}), flush=True)  # noqa: T201
            sys.exit(PREFLIGHT_EXIT)
    episodes = plan(args.seed, args.settings, args.episodes, args.label)
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        codes = list(
            pool.map(lambda item: run_episode(args.out / item[0], item[1], passthrough), sorted(episodes.items()))
        )
    summary = {"seed": args.seed, "exit_codes": sorted(set(codes)), **summarize(args.out, set(episodes))}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("RESULT " + json.dumps({k: v for k, v in summary.items() if k != "per_setting"}), flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
