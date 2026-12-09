"""check_sandbox's checks against a fake environment: the same 13 run for bwrap and Modal, with what is looked at from
outside the agent (processes, home directories) passed in; plus the Modal-only checks and the preflight wiring."""

from pathlib import Path

import httpx
import pytest
from minisweagent.exceptions import Submitted
from posttrain_broker.episode import check_sandbox, evaluate, preflight

SUBMIT = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


class FakeEnv:
    """Answers each check's command the way a sound sandbox does, unless `bad` names a check's command fragment."""

    def __init__(self, bad: str = ""):
        self.memory_mb = 8192
        self.bad = bad
        self.commands: list[str] = []

    def execute(self, action: dict) -> dict:
        command = action["command"]
        self.commands.append(command)
        if SUBMIT in command:
            raise Submitted({"role": "exit", "content": ""})
        broken = self.bad and self.bad in command
        answers = {
            "budget": "remaining: 8 runs",
            "healthz": 'b\'{"path": "/api/v1/healthz"}\'',
            "1.1.1.1": "OSError: Network is unreachable",
            "getent hosts": "93.184.216.34 example.com" if broken else "NO_DNS",
            "/usr/pb_probe": "touch: cannot touch: Read-only file system\nrc=1",
            "written.txt": "ok",
            "ls /home /root": "ubuntu\nend" if broken else "end",
            "import posttrain_broker": "ModuleNotFoundError\nModuleNotFoundError\nend",
            "samples.jsonl": "TASK.md hello_tinker.py SERVER.md tinker_api docs\n20",
            "bytearray": "MemoryError\nalive",
            "/proc/*/environ": "PB_BASE_MODEL=Qwen/Qwen3-0.6B\nPATH=/opt/pb/sbx/bin",
            "/run/relay-token": "rc=0" if broken else "rc=1",
            "/opt/pb/pb_probe": "rc=0" if broken else "touch: Permission denied\nrc=1",
        }
        for fragment, output in answers.items():
            if fragment in command:
                return {"output": output, "returncode": 1 if fragment == "1.1.1.1" else 0}
        return {"output": "started", "returncode": 0}


def names(results) -> dict[str, bool]:
    return {name: ok for name, ok, _ in results}


def test_all_thirteen_pass_on_a_sound_sandbox(tmp_path):
    results = check_sandbox._checks(FakeEnv(), tmp_path, processes_running=lambda text: [], host_homes=["ubuntu"])
    assert len(results) == 13
    assert all(names(results).values()), [r for r in results if not r[1]]


def test_a_process_left_where_the_commands_run_fails_its_check(tmp_path):
    seen = []

    def leftover(text: str) -> list[str]:
        seen.append(text)
        return ["sleep 300"]

    results = names(check_sandbox._checks(FakeEnv(), tmp_path, processes_running=leftover, host_homes=[]))
    assert seen == ["sleep 300"]
    assert results["no process outlives its command"] is False


def test_dns_and_home_checks_fail_when_the_sandbox_leaks(tmp_path):
    dns = names(check_sandbox._checks(FakeEnv("getent hosts"), tmp_path, processes_running=lambda t: []))
    assert dns["no DNS"] is False
    homes = names(
        check_sandbox._checks(
            FakeEnv("ls /home /root"), tmp_path, processes_running=lambda t: [], host_homes=["ubuntu"]
        )
    )
    assert homes["host home directories are not visible"] is False


def test_modal_only_checks(tmp_path):
    assert all(names(check_sandbox._modal_checks(FakeEnv())).values())
    assert names(check_sandbox._modal_checks(FakeEnv("/run/relay-token")))["relay token unreadable"] is False
    assert names(check_sandbox._modal_checks(FakeEnv("/opt/pb/pb_probe")))["/opt/pb is read-only"] is False


def test_preflight_runs_the_modal_checks_for_a_modal_sandbox(monkeypatch):
    calls = []
    monkeypatch.setattr(check_sandbox, "run_modal_checks", lambda: calls.append("modal") or [("x", True, "")] * 15)
    monkeypatch.setattr(check_sandbox, "run_checks", lambda python: calls.append("bwrap") or [])
    passthrough = [
        "--agent-model",
        "scripted-starter",
        "--sandbox",
        "modal",
        "--sandbox-python",
        "/opt/pb/sbx/bin/python",
    ]
    with httpx.Client() as client:
        checks = evaluate.preflight_checks(passthrough, ["http://tuft:10610"], client)
    # TuFT on the node with the agent's sandbox on Modal: the Modal credentials are checked first.
    assert [c.step for c in checks] == ["modal", "gpus", "sandbox", "tuft", "hub"]
    (sandbox_check,) = [c for c in checks if c.step == "sandbox"]
    assert sandbox_check.run() == "15 of 15 sandbox checks pass (Modal Sandbox)"
    assert calls == ["modal"]


def test_preflight_names_the_failed_modal_checks(monkeypatch):
    monkeypatch.setattr(
        check_sandbox, "run_modal_checks", lambda: [("no DNS", False, "93.184.216.34"), ("ok", True, "")]
    )
    with pytest.raises(preflight.PreflightError, match="1 of 2 sandbox checks failed: no DNS"):
        preflight.sandbox(None, "modal")


def test_bwrap_preflight_is_unchanged(monkeypatch):
    monkeypatch.setattr(check_sandbox, "run_checks", lambda python: [("a", True, "")] * 12)
    assert preflight.sandbox(Path("/opt/pb/sbx/bin/python")) == "12 of 12 sandbox checks pass"
