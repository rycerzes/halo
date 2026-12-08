"""Check the episode sandbox on this machine (Linux with bwrap): `python -m posttrain_broker.episode.check_sandbox
--sandbox-python /path/to/venv/bin/python`.

Runs commands through `SandboxEnvironment` against a broker with a fake TuFT and prints one line per check. Exits 1
if any check fails. The checks are the S2 gate: the broker is reachable, nothing else on the network is, the
system is read-only, no process outlives its command, the task generators can't be imported, the broker's
environment (its keys) does not reach the sandbox, and the submit marker still ends the episode.
"""

import argparse
import json
import os
import secrets
import sys
import tempfile
from collections.abc import Iterator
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


def _checks(env: SandboxEnvironment, workspace: Path) -> list[tuple[str, bool, str]]:
    def run(command: str) -> dict:
        return env.execute({"command": command})

    results = []
    out = run("budget")
    results.append(
        (
            "broker reachable through the bridge",
            out["returncode"] == 0 and "remaining" in out["output"],
            out["output"][:200],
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
            out["output"].strip().splitlines()[-1] == "end"
            and not any(p.name in out["output"] for p in Path("/home").glob("*")),
            out["output"][-200:],
        )
    )
    run("sleep 300 & echo started")
    leftover = "; ".join(_processes_running("sleep 300"))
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


def run_checks(sandbox_python: Path) -> list[tuple[str, bool, str]]:
    """Run every check against a throwaway workspace and a broker with a fake TuFT: (name, passed, detail)."""
    root = Path(tempfile.mkdtemp(prefix="pbchk-", dir="/tmp"))
    spec = EpisodeSpec(task_id="string_transform", base_model="Qwen/Qwen3-0.6B", tier=1)
    workspace = build(root / "ws", spec, TASKS["string_transform"], Budget())
    fake = httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"path": r.url.path})), base_url="http://tuft"
    )
    state = BrokerState(meter=Meter(Budget()), dev_eval=lambda path: {"accuracy": 0.0}, base_model=spec.base_model)
    servers = Servers(root / "s", "http://tuft", "tml-real", state, client=fake)
    env = SandboxEnvironment(
        workspace=workspace, socket_dir=root / "s", python=sandbox_python, base_model=spec.base_model, timeout=60
    )
    try:
        return _checks(env, workspace)
    finally:
        servers.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sandbox-python", type=Path, required=True)
    args = parser.parse_args()
    results = run_checks(args.sandbox_python)
    for name, ok, detail in results:
        print(json.dumps({"check": name, "ok": ok, "detail": detail}))  # noqa: T201
    sys.exit(0 if all(ok for _, ok, _ in results) else 1)


if __name__ == "__main__":
    main()
