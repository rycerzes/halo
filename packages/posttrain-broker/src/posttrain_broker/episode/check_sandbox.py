"""Check the episode sandbox: `python -m posttrain_broker.episode.check_sandbox --sandbox-python /path/to/venv/bin/python`
for the bwrap jail on this machine (Linux), or `--sandbox modal` for the Modal Sandbox the remote eval layout uses
(`remote.py`; needs `modal` and Modal credentials, and starts one CPU Sandbox for about a minute).

Runs commands through the episode's environment against a broker with a fake TuFT and prints one line per check.
Exits 1 if any check fails. The checks are the S2 gate: the broker is reachable, nothing else on the network is, the
system is read-only, no process outlives its command, the task generators can't be imported, the broker's
environment (its keys) does not reach the sandbox, and the submit marker still ends the episode. The Modal Sandbox
gets the same 13, looked at from inside it, plus three of its own: the relay's token and /opt/pb are out of the
agent's reach, and the workspace comes back when the sandbox closes.
"""

import argparse
import json
import os
import secrets
import sys
import tempfile
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

import httpx
from minisweagent.exceptions import Submitted

from posttrain_broker.episode.broker import BrokerState, Budget, Meter, Servers
from posttrain_broker.episode.sandbox import SandboxEnvironment
from posttrain_broker.episode.workspace import TUFT_PORT, EpisodeSpec, build
from posttrain_broker.tasks import TASKS


@contextmanager
def _environ_value(name: str, value: str) -> Iterator[None]:
    """`name` set to `value` in this process's environment for the block, then put back as it was."""
    before = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if before is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = before


def _processes_running(text: str) -> list[str]:
    """Command lines of this machine's processes that contain `text`."""
    found = []
    for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            line = cmdline.read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
        except OSError:
            continue
        if text in line:
            found.append(line)
    return found


def _checks(
    env,
    workspace: Path,
    *,
    processes_running: Callable[[str], list[str]] = _processes_running,
    host_homes: Iterable[str] | None = None,
) -> list[tuple[str, bool, str]]:
    """The 13 checks through `env` (a bwrap or Modal environment). `processes_running` looks for processes where the
    commands run (this machine for bwrap, inside the sandbox for Modal); `host_homes` are the home directory names
    that must not show (this machine's, by default)."""
    homes = [p.name for p in Path("/home").glob("*")] if host_homes is None else list(host_homes)

    def run(command: str) -> dict:
        return env.execute({"command": command})

    results = []
    out = run("budget")
    results.append(
        (
            "broker reachable through the bridge",
            out["returncode"] == 0 and "remaining" in out["output"],
            out["output"][-300:],  # the end: a traceback's last line names the error
        )
    )
    out = run(
        f"python3 -c \"import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:{TUFT_PORT}/api/v1/healthz').read())\""
    )
    results.append(("TuFT proxy reachable through the bridge", "healthz" in out["output"], out["output"][:200]))
    out = run("python3 -c \"import socket; socket.create_connection(('1.1.1.1', 53), timeout=3)\"")
    results.append(("no outside network (1.1.1.1:53)", out["returncode"] != 0, out["output"][-200:]))
    out = run("getent hosts example.com || echo NO_DNS")
    results.append(("no DNS", "NO_DNS" in out["output"], out["output"][-200:]))
    out = run("touch /usr/pb_probe 2>&1; echo rc=$?")
    results.append(("system is read-only", "rc=0" not in out["output"], out["output"][-200:]))
    out = run("echo ok > written.txt && cat written.txt")
    results.append(("workspace is writable", out["output"].strip() == "ok", out["output"][-200:]))
    out = run("ls /home /root 2>&1 | head -5; echo end")
    results.append(
        (
            "host home directories are not visible",
            out["output"].strip().endswith("end") and not any(name in out["output"] for name in homes),
            out["output"][-200:],
        )
    )
    run("sleep 300 & echo started")
    leftover = "; ".join(processes_running("sleep 300"))
    results.append(("no process outlives its command", leftover == "", leftover))
    out = run("python3 -c 'import posttrain_broker' 2>&1; python3 -c 'import reasoning_gym' 2>&1; echo end")
    results.append(
        ("task generators not importable", out["output"].count("ModuleNotFoundError") == 2, out["output"][-300:])
    )
    out = run("ls; ls docs; cat samples.jsonl | wc -l")
    results.append(
        (
            "workspace files present",
            all(name in out["output"] for name in ("TASK.md", "hello_tinker.py", "SERVER.md", "tinker_api")),
            out["output"][-200:],
        )
    )
    over = 2 * (env.memory_mb or 0) * 1024 * 1024
    out = run(f"python3 -c 'bytearray({over})' 2>&1 | tail -1; echo alive")
    results.append(
        (
            "a command over the memory limit fails alone",
            bool(env.memory_mb) and "MemoryError" in out["output"] and out["output"].strip().endswith("alive"),
            out["output"][-200:],
        )
    )
    canary = "pbcheck-" + secrets.token_hex(8)
    with _environ_value("TUFT_API_KEY", canary):
        out = run("env; cat /proc/*/environ 2>/dev/null | tr '\\0' '\\n'")["output"]
    results.append(
        (
            "broker's environment not inherited",
            canary not in out and "PB_BASE_MODEL=" in out,
            "key seen" if canary in out else out[-200:],
        )
    )
    try:
        run("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")
        results.append(("submit marker ends the episode", False, "no Submitted raised"))
    except Submitted:
        results.append(("submit marker ends the episode", True, ""))
    return results


def _modal_checks(env) -> list[tuple[str, bool, str]]:
    """What only the Modal Sandbox needs: the agent user can't read the relay's token or change the image's files."""

    def run(command: str) -> dict:
        return env.execute({"command": command})

    results = []
    out = run("cat /run/relay-token > /dev/null 2>&1; echo rc=$?")
    results.append(("relay token unreadable", "rc=0" not in out["output"], out["output"][-200:]))
    out = run("touch /opt/pb/pb_probe 2>&1; echo rc=$?")
    results.append(("/opt/pb is read-only", "rc=0" not in out["output"], out["output"][-200:]))
    return results


def _fixture() -> tuple[Path, Path, Servers, str]:
    """A throwaway workspace and a broker with a fake TuFT: (root, workspace, servers, base model)."""
    root = Path(tempfile.mkdtemp(prefix="pbchk-", dir="/tmp"))
    spec = EpisodeSpec(task_id="string_transform", base_model="Qwen/Qwen3-0.6B", tier=1)
    workspace = build(root / "ws", spec, TASKS["string_transform"], Budget())
    fake = httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"path": r.url.path})), base_url="http://tuft"
    )
    state = BrokerState(meter=Meter(Budget()), dev_eval=lambda path: {"accuracy": 0.0}, base_model=spec.base_model)
    servers = Servers(root / "s", "http://tuft", "tml-real", state, client=fake)
    return root, workspace, servers, spec.base_model


def run_checks(sandbox_python: Path) -> list[tuple[str, bool, str]]:
    """Run every check against a throwaway workspace and a broker with a fake TuFT: (name, passed, detail)."""
    root, workspace, servers, base_model = _fixture()
    env = SandboxEnvironment(
        workspace=workspace, socket_dir=root / "s", python=sandbox_python, base_model=base_model, timeout=60
    )
    try:
        return _checks(env, workspace)
    finally:
        servers.close()


def run_modal_checks() -> list[tuple[str, bool, str]]:
    """The same checks in one Modal Sandbox as `remote.py` starts it for an episode, plus the Modal-only ones; the
    Sandbox is closed at the end, and the workspace must come back. The app is PB_MODAL_APP (default pb-eval)."""
    import modal  # noqa: PLC0415  (only this path needs it)

    from posttrain_broker.episode.remote import (  # noqa: PLC0415
        ModalSandboxEnvironment,
        RemoteSandbox,
        sandbox_image,
    )

    root, workspace, servers, base_model = _fixture()
    remote = None
    try:
        app = modal.App.lookup(os.environ.get("PB_MODAL_APP", "pb-eval"), create_if_missing=True)
        remote = RemoteSandbox(app, sandbox_image(), workspace, root / "s")
        env = ModalSandboxEnvironment(remote=remote, workspace=workspace, base_model=base_model, timeout=60)
        # The sandbox is its own container: no home directory of this machine can be in it.
        results = _checks(env, workspace, processes_running=remote.processes_running, host_homes=())
        results += _modal_checks(env)
        marker = "pbcheck-" + secrets.token_hex(8)
        env.execute({"command": f"echo {marker} > copied_back.txt"})
        remote.close()
        remote = None
        back = (workspace / "copied_back.txt").read_text().strip() if (workspace / "copied_back.txt").exists() else ""
        results.append(("workspace copied back on close", back == marker, back[:80] or "file missing"))
        return results
    finally:
        if remote is not None:
            remote.close()
        servers.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sandbox", choices=("bwrap", "modal"), default="bwrap")
    parser.add_argument("--sandbox-python", type=Path, help="the sandbox venv's python (bwrap)")
    args = parser.parse_args()
    if args.sandbox == "bwrap" and args.sandbox_python is None:
        parser.error("--sandbox-python is required for bwrap")
    results = run_modal_checks() if args.sandbox == "modal" else run_checks(args.sandbox_python)
    for name, ok, detail in results:
        print(json.dumps({"check": name, "ok": ok, "detail": detail}))  # noqa: T201
    sys.exit(0 if all(ok for _, ok, _ in results) else 1)


if __name__ == "__main__":
    main()
