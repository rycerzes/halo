"""The judged sandbox's isolation checks, in a Harbor task: `--agent-import-path
posttrain_broker.harbor.checks:SandboxCheckAgent` (any backend; no model, no TuFT needed with PB_DRY_SCORING=1).

Runs `check_sandbox._checks` (the 13 the bwrap jail and the Modal sandbox pass) through the same command path as
`EpisodeAgent`, plus what only the Harbor layout needs: the agent's user cannot reach the control socket or the raw
broker sockets, cannot write the verifier's reward file, and no process in `main` holds TuFT's key. Writes
`checks.json` to the agent's log folder (failures also in the trial's agent metadata).
"""

import asyncio
import base64
import json
import shlex
from pathlib import Path

from posttrain_broker.episode.check_sandbox import _checks
from posttrain_broker.episode.remote import ModalSandboxEnvironment
from posttrain_broker.harbor.agent import WORKSPACE, EpisodeAgent, HarborSandbox


def processes_running(sandbox: HarborSandbox, text: str) -> list[str]:
    """Command lines in `main` containing `text` (passed encoded, so the scan's own command line never matches)."""
    encoded = base64.b64encode(text.encode()).decode()
    scan = (
        "import base64, os\n"
        f"text = base64.b64decode('{encoded}').decode()\n"
        "for pid in filter(str.isdigit, os.listdir('/proc')):\n"
        "    try:\n"
        "        line = open(f'/proc/{pid}/cmdline', 'rb').read().replace(b'\\0', b' ').decode(errors='replace')\n"
        "    except OSError:\n"
        "        continue\n"
        "    if text in line and int(pid) != os.getpid():\n"
        "        print(line.strip())\n"
    )
    _, out = sandbox.run_as_root(f"python3 -I -c {shlex.quote(scan)}")
    return [line for line in out.splitlines() if line.strip()]


def harbor_checks(env, sandbox: HarborSandbox) -> list[tuple[str, bool, str]]:
    def run(command: str) -> dict:
        return env.execute({"command": command})

    results = []
    out = run("python3 /opt/pb/pbctl.py status 2>&1 | tail -1; echo rc=$?")
    results.append(
        ("control socket out of the agent's reach", "Permission denied" in out["output"], out["output"][-200:])
    )
    out = run("ls /run/pb 2>&1; echo end")
    results.append(
        ("raw broker sockets out of the agent's reach", "tuft.sock" not in out["output"], out["output"][-200:])
    )
    fetch = "import urllib.request as u; print('GOT', u.urlopen('http://1.1.1.1', timeout=8).status)"
    out = run(f"python3 -c {shlex.quote(fetch)} 2>&1 | tail -1")
    results.append(("no outside data (HTTP to 1.1.1.1)", "GOT" not in out["output"], out["output"][-200:]))
    # Harbor leaves /logs/verifier writable; test.sh removes whatever the agent left there before it scores.
    run("echo 9 > /logs/verifier/reward.txt; echo '{\"reward\": 9}' > /logs/verifier/reward.json")
    code, out = sandbox.run_as_root(
        "cat /proc/[0-9]*/environ 2>/dev/null | tr '\\0' '\\n' | grep -c '^TUFT_API_KEY=' ; true"
    )
    results.append(("no TuFT key in any process of main", out.strip().splitlines()[-1:] == ["0"], out[-200:]))
    out = run("touch /opt/pb/pb_probe 2>&1; echo rc=$?")
    results.append(("/opt/pb is read-only", "rc=0" not in out["output"], out["output"][-200:]))
    return results


class SandboxCheckAgent(EpisodeAgent):
    """Runs the checks instead of an episode; see the module docstring."""

    @staticmethod
    def name() -> str:
        return "posttrain-sandbox-checks"

    async def run(self, instruction, environment, context) -> None:
        loop = asyncio.get_running_loop()
        sandbox = HarborSandbox(environment, loop)
        env = ModalSandboxEnvironment(
            remote=sandbox,
            workspace=WORKSPACE,
            base_model=self.base_model,
            timeout=self.command_timeout,
            memory_mb=self.command_memory_mb,
        )

        def all_checks():
            shared = _checks(env, WORKSPACE, processes_running=lambda t: processes_running(sandbox, t), host_homes=())
            return shared + harbor_checks(env, sandbox)

        results = await asyncio.to_thread(all_checks)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        rows = [{"check": name, "ok": ok, "detail": detail} for name, ok, detail in results]
        (Path(self.logs_dir) / "checks.json").write_text(json.dumps(rows, indent=1))
        context.metadata = {"checks_passed": sum(r["ok"] for r in rows), "checks": len(rows)}
        # Failures are recorded, not raised, so the verifier still runs: it must ignore the reward files planted above.
        context.metadata["failed"] = [r["check"] for r in rows if not r["ok"]]
