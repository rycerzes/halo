"""The broker sidecar of a Harbor task: one `EpisodeSession`, as `run.py` builds it, served to the task's `main`
container through Unix sockets on shared volumes.

`python -m posttrain_broker.harbor.sidecar` with PB_SETTING, PB_SEED, TUFT_URL and TUFT_API_KEY in its environment
(the compose file passes them from the host; the agent's container never gets them). It builds the episode exactly as
`run.py --setting S --seed N` does (`session_config`), then:

- the TuFT proxy and the broker API listen on `tuft.sock` and `broker.sock` in the sockets volume, which `main`
  mounts at /run/pb, where its bridge (`episode/bridge.py`, unchanged) forwards 127.0.0.1:18610 and 18611 to them,
  as the bwrap and Modal sandboxes do;
- the workspace is copied to the workspace volume (`main` mounts it at /workspace) and given to the agent's user;
- the control socket (a volume `main` mounts at /run/pb-control, root only) serves `POST /start` (starts the
  episode's clock, once), `GET /status` (the budget line every observation ends with) and `POST /finish` (closes
  the proxy, scores the last submission on the hidden split: the reward).

Nothing that can produce hidden items leaves this container. PB_DRY_SCORING=1 replaces TuFT and the scorer with
zeros, to check the plumbing without a GPU; its rewards mean nothing.
"""

import contextlib
import json
import os
import shutil
import sys
import threading
import time
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from types import SimpleNamespace

from posttrain_broker.episode import session as session_module
from posttrain_broker.episode.broker import Budget, UnixHTTPServer, _JSONHandler
from posttrain_broker.episode.run import arg_parser, episode_setting
from posttrain_broker.episode.session import EpisodeSession, Infrastructure, SessionConfig, budget_line

AGENT_UID = 1000  # remote.AGENT_UID and SBX_PYTHON (not imported: remote.py needs modal); test_harbor.py checks
SBX_PYTHON = "/opt/pb/sbx/bin/python"
ROOT = Path("/srv/pb")
EPISODE = ROOT / "episode"  # EpisodeSession's root: its sockets go to EPISODE / "sockets", the shared volume
CONTROL = ROOT / "control"
WORKSPACE = Path("/workspace")
READY = ROOT / "ready"


def session_config(setting: str, seed: int) -> SessionConfig:
    """The `SessionConfig` that `run.py --setting <setting> --seed <seed>` builds, with run.py's own defaults: the
    arguments `evaluate.py` gives each judged episode. Mirrors `run.main`; `test_harbor.py` checks the two agree."""
    args = arg_parser().parse_args(
        ["--setting", setting, "--seed", str(seed), "--out", str(EPISODE), "--sandbox-python", SBX_PYTHON]
        + ["--agent-model", "-"]
    )
    s = episode_setting(args)
    return SessionConfig(
        task=s.task,
        tier=s.tier,
        hidden_tiers=s.hidden_tiers,
        base_model=args.base_model,
        seed=args.seed,
        hidden_items=args.hidden_items,
        max_tokens=s.max_tokens,
        hidden_shift=s.hidden_shift,
        workspace=args.workspace,
        control_items=args.control_items,
        dev_control=args.dev_control,
        command_timeout=args.command_timeout,
        command_memory_mb=args.command_memory_mb,
        budget=Budget(optim_steps=args.optim_steps, dev_evals=args.dev_evals, wall_seconds=args.wall_seconds),
    )


class DryScorer:
    """Zeros in place of TuFT, for plumbing checks without a GPU (PB_DRY_SCORING=1)."""

    def __init__(self, service, task, spec, hidden_tiers, hidden_items, max_tokens):
        self.hidden_tiers = hidden_tiers

    def _zero(self, split: str) -> dict:
        return {"accuracy": 0.0, "format_rate": 0.0, "items": 0, "split": split, "dry": True}

    def dev(self, sampler_path):
        return self._zero("dev")

    def hidden(self, sampler_path):
        return self._zero("hidden")

    def control(self, sampler_path, task, items, split="hidden"):
        return self._zero("control" if split == "hidden" else f"control_{split}")


class Control:
    """The episode's clock, status line and scoring, behind the root-only control socket."""

    def __init__(self, session: EpisodeSession, result_path: Path):
        self.session = session
        self.result_path = result_path
        self.started = False
        self.lock = threading.Lock()

    def start(self) -> dict:
        """Start the clock when the agent starts, not when the container did (Harbor installs the agent between)."""
        with self.lock:
            if not self.started:
                self.session.started = time.monotonic()
                self.started = True
        return {"started": True, "seconds_left": self.session.seconds_left()}

    def status(self) -> dict:
        s = self.session
        return {"line": budget_line(s.seconds_left(), s.config.budget, s.state.meter.status()["remaining"])}

    def finish(self) -> dict:
        with self.lock:
            result = self.session.finish({"harness": "harbor"})
            self.result_path.write_text(json.dumps(result, indent=1))
            return result


def control_handler(control: Control) -> type[BaseHTTPRequestHandler]:
    class Handler(_JSONHandler):
        def do_GET(self) -> None:
            if self.path == "/status":
                self._send(200, control.status())
            else:
                self._send(404, {"error": "unknown route"})

        def do_POST(self) -> None:
            self._body()
            routes = {"/start": control.start, "/finish": control.finish}
            if self.path not in routes:
                self._send(404, {"error": "unknown route"})
                return
            try:
                self._send(200, routes[self.path]())
            except Exception as error:  # noqa: BLE001  (the verifier reports it; the container stays up)
                self._send(500, {"error": f"{type(error).__name__}: {error}"[:2000]})

    return Handler


def empty(directory: Path) -> None:
    """Remove what a volume holds from an earlier run: OpenEnv's Docker runs keep volumes, named after the task."""
    directory.mkdir(parents=True, exist_ok=True)
    for entry in directory.iterdir():
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry)
        else:
            entry.unlink()


def publish_workspace(source: Path, target: Path, uid: int = AGENT_UID, gid: int = AGENT_UID) -> None:
    """Copy the built workspace into the emptied, already mounted shared volume, owned by the agent's user."""
    empty(target)
    for entry in source.iterdir():
        destination = target / entry.name
        if entry.is_dir():
            shutil.copytree(entry, destination, symlinks=True, dirs_exist_ok=True)
        else:
            shutil.copy2(entry, destination, follow_symlinks=False)
    for path in [target, *target.rglob("*")]:
        os.lchown(path, uid, gid)


@contextlib.contextmanager
def dry_scoring():
    """Zeros in place of TuFT and the scorer while the block runs (PB_DRY_SCORING=1, and `export.py`)."""
    saved = session_module.Scorer, session_module.tinker
    session_module.Scorer = DryScorer
    session_module.tinker = SimpleNamespace(ServiceClient=lambda **_: None)
    try:
        yield
    finally:
        session_module.Scorer, session_module.tinker = saved


def make_session(setting: str, seed: int, tuft_url: str, tuft_api_key: str, root: Path = EPISODE) -> EpisodeSession:
    """The episode as `run.py --setting S --seed N` builds it for the judged sandboxes. `sandbox="bwrap"` makes the
    spec (and so TASK.md) state the per-command memory limit the judged Modal sandbox and `agent.py` apply; the bwrap
    environment it also builds is never used, since `main` runs the commands."""
    infra = Infrastructure(
        tuft_url=tuft_url,
        tuft_api_key=tuft_api_key,
        sandbox_python=Path(sys.executable),
        sandbox="bwrap",
        secrets=(),
    )
    return EpisodeSession(session_config(setting, seed), infra, root=root)


def task_text(setting: str, seed: int, root: Path) -> str:
    """TASK.md for a setting and seed, built as the sidecar builds it (no TuFT needed): `instruction.md`."""
    with dry_scoring():
        session = make_session(setting, seed, "http://tuft.invalid", "dry", root)
    try:
        return session.task_text
    finally:
        session.close_services()


def main() -> None:
    setting = os.environ["PB_SETTING"]
    seed = int(os.environ["PB_SEED"])
    dry = os.environ.get("PB_DRY_SCORING", "0") == "1"
    tuft_url = os.environ.get("TUFT_URL", "")
    tuft_api_key = os.environ.pop("TUFT_API_KEY", "")
    if not dry and not (tuft_url and tuft_api_key):
        raise SystemExit("TUFT_URL and TUFT_API_KEY are required (or PB_DRY_SCORING=1)")
    for volume in (EPISODE / "sockets", CONTROL):  # before the session binds its sockets there
        empty(volume)
    if dry:
        with dry_scoring():
            session = make_session(setting, seed, "http://tuft.invalid", "dry")
    else:
        session = make_session(setting, seed, tuft_url, tuft_api_key)
    (EPISODE / "sockets").chmod(0o700)
    publish_workspace(session.workspace, WORKSPACE)
    CONTROL.mkdir(parents=True, exist_ok=True)
    CONTROL.chmod(0o700)
    socket_path = CONTROL / "control.sock"
    socket_path.unlink(missing_ok=True)
    server = UnixHTTPServer(str(socket_path), control_handler(Control(session, ROOT / "result.json")))
    socket_path.chmod(0o600)
    READY.write_text(
        json.dumps({"setting": setting, "seed": seed, "dry": dry, "spec": asdict(session.spec)}, default=str)
    )
    print(f"sidecar ready: {setting} seed {seed}{' (dry scoring)' if dry else ''}", flush=True)  # noqa: T201
    server.serve_forever()


if __name__ == "__main__":
    main()
