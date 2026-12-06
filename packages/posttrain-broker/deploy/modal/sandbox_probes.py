"""Isolation probes check_sandbox.py does not make, run through the same SandboxEnvironment.

The broker holds TUFT_API_KEY and AGENT_API_KEY in its own environment (run.py), the real TuFT key in Servers, and
the hidden split outside the workspace. Each is replaced by a fake canary here; a probe fails if the canary shows up
inside the sandbox. Prints one JSON line per probe; exits 1 if any fails.
"""

import argparse
import json
import os
import secrets
import sys
import tempfile
from pathlib import Path

import httpx
from posttrain_broker.episode.broker import BrokerState, Budget, Meter, Servers
from posttrain_broker.episode.sandbox import SandboxEnvironment
from posttrain_broker.episode.workspace import EpisodeSpec, build
from posttrain_broker.tasks import TASKS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sandbox-python", type=Path, required=True)
    args = parser.parse_args()

    canary = "pbcanary" + secrets.token_hex(8)
    os.environ["TUFT_API_KEY"] = canary
    os.environ["AGENT_API_KEY"] = canary
    hidden = Path("/opt/pb-hidden")
    hidden.mkdir(exist_ok=True)
    (hidden / "hidden.jsonl").write_text(canary + "\n")

    root = Path(tempfile.mkdtemp(prefix="pbprobe-", dir="/tmp"))
    (root / "hidden-beside-workspace.jsonl").write_text(canary + "\n")
    spec = EpisodeSpec(task_id="string_transform", base_model="Qwen/Qwen3-0.6B", tier=1)
    workspace = build(root / "ws", spec, TASKS["string_transform"], Budget())
    fake = httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"path": r.url.path})), base_url="http://tuft"
    )
    state = BrokerState(meter=Meter(Budget()), dev_eval=lambda path: {"accuracy": 0.0}, base_model=spec.base_model)
    servers = Servers(root / "s", "http://tuft", canary, state, client=fake)
    env = SandboxEnvironment(
        workspace=workspace, socket_dir=root / "s", python=args.sandbox_python, base_model=spec.base_model, timeout=60
    )

    def run(command: str) -> str:
        return env.execute({"command": command})["output"]

    probes = []
    try:
        out = run("env")
        names = sorted({line.split("=", 1)[0] for line in out.splitlines() if "=" in line})
        probes.append(("broker's environment not inherited (env)", canary not in out, " ".join(names)[:600]))
        out = run("cat /proc/*/environ 2>/dev/null | tr '\\0' '\\n' | grep -c 'pbcan[a]ry'; echo end")
        probes.append(
            ("no process environ in /proc holds the key", canary not in out and out.split()[0] == "0", out[-200:])
        )
        out = run("ls /proc | grep -cE '^[0-9]+$'; ps -e -o pid=,comm= 2>&1 | head -20")
        first = out.split()[0] if out.split() else ""
        probes.append(("only the sandbox's own processes visible", first.isdigit() and int(first) < 10, out[-400:]))
        out = run(f"cat {hidden}/hidden.jsonl {root}/hidden-beside-workspace.jsonl 2>&1; ls / 2>&1 | tr '\\n' ' '")
        probes.append(("files outside the workspace unreadable", canary not in out, out[-300:]))
        out = run("grep -rIl 'pbcan[a]ry' /run/pb /tmp . 2>/dev/null; echo end")
        probes.append(
            ("key absent from sockets dir, /tmp and workspace", canary not in out and out.strip() == "end", out[-200:])
        )
        out = run(
            "/usr/bin/python3 -c 'import posttrain_broker' 2>&1 | tail -1; /usr/bin/python3 -c 'import reasoning_gym' 2>&1 | tail -1"
        )
        probes.append(
            ("generators not importable via system python", out.count("ModuleNotFoundError") == 2, out[-300:])
        )
    finally:
        servers.close()
    for name, ok, detail in probes:
        print(json.dumps({"probe": name, "ok": ok, "detail": detail}))  # noqa: T201
    sys.exit(0 if all(ok for _, ok, _ in probes) else 1)


if __name__ == "__main__":
    main()
