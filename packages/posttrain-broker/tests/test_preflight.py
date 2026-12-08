import os
import subprocess
import sys
from pathlib import Path

import httpx
import pytest
from posttrain_broker.episode import check_sandbox, evaluate, preflight, sandbox


def fake_client(routes: dict[str, httpx.Response]) -> httpx.Client:
    """A client whose requests are answered from `routes` by path; anything else is a 404."""
    return httpx.Client(transport=httpx.MockTransport(lambda r: routes.get(r.url.path, httpx.Response(404))))


def check(name: str, outcome: str | Exception, ran: list[str]) -> preflight.Check:
    def go() -> str:
        ran.append(name)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return preflight.Check(name, name, go)


def test_run_stops_at_the_first_failure_and_names_it():
    ran, lines = [], []
    checks = [
        check("a", "fine", ran),
        check("b", preflight.PreflightError("vLLM is down"), ran),
        check("c", "never reached", ran),
    ]
    with pytest.raises(preflight.PreflightError):
        preflight.run(checks, emit=lines.append)
    assert ran == ["a", "b"]
    assert lines == ["PREFLIGHT ok   a: fine", "PREFLIGHT FAIL b: vLLM is down"]


def test_vllm_check_wants_the_served_name_of_the_agent_model():
    client = fake_client({"/v1/models": httpx.Response(200, json={"data": [{"id": "lightning"}]})})
    assert "serves lightning" in preflight.vllm("http://vllm/v1", "openai/lightning", client)
    with pytest.raises(preflight.PreflightError, match="not 'other'"):
        preflight.vllm("http://vllm/v1", "openai/other", client)


def test_vllm_check_wants_a_key_the_server_accepts():
    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "lightning"}]})
        if request.url.path == "/v1/chat/completions":
            ok = request.headers.get("Authorization") == "Bearer right"
            return httpx.Response(200 if ok else 401, json={})
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(answer))
    with pytest.raises(preflight.PreflightError, match="AGENT_API_KEY is not set"):
        preflight.vllm("http://vllm/v1", "openai/lightning", client, "")
    with pytest.raises(preflight.PreflightError, match="refused a completion"):
        preflight.vllm("http://vllm/v1", "openai/lightning", client, "wrong")
    assert "answers with the agent's key" in preflight.vllm("http://vllm/v1", "openai/lightning", client, "right")


def test_evaluate_checks_the_agent_key_unless_a_provider_brings_its_own(monkeypatch):
    client = fake_client({"/v1/models": httpx.Response(200, json={"data": [{"id": "lightning"}]})})
    passthrough = ["--agent-model", "openai/lightning", "--agent-api-base", "http://vllm/v1"]
    monkeypatch.delenv("AGENT_API_KEY", raising=False)
    (vllm_check,) = [c for c in evaluate.preflight_checks(passthrough, [], client) if c.step == "vllm"]
    with pytest.raises(preflight.PreflightError, match="AGENT_API_KEY is not set"):
        vllm_check.run()
    with_provider = passthrough + ["--agent-provider", "nebius"]
    (vllm_check,) = [c for c in evaluate.preflight_checks(with_provider, [], client) if c.step == "vllm"]
    assert vllm_check.run() == "http://vllm/v1 serves lightning"


def test_vllm_tuft_and_hub_checks_fail_when_the_server_does_not_answer():
    client = fake_client({})
    with pytest.raises(preflight.PreflightError, match="vLLM at http://vllm/v1 does not answer"):
        preflight.vllm("http://vllm/v1", "openai/lightning", client)
    with pytest.raises(preflight.PreflightError, match="TuFT at http://tuft:10610 does not answer"):
        preflight.tuft("http://tuft:10610", client)
    with pytest.raises(preflight.PreflightError, match="Hugging Face Hub"):
        preflight.hub("Qwen/Qwen3-0.6B", client)


def test_tuft_and_hub_checks_pass_on_a_healthy_answer():
    client = fake_client(
        {"/api/v1/healthz": httpx.Response(200), "/api/models/Qwen/Qwen3-0.6B": httpx.Response(200, json={})}
    )
    assert preflight.tuft("http://tuft:10610", client) == "http://tuft:10610 answers"
    assert "reachable" in preflight.hub("Qwen/Qwen3-0.6B", client)


def steps(checks: list[preflight.Check]) -> list[str]:
    return [c.step for c in checks]


def test_evaluate_checks_everything_a_real_agent_needs():
    passthrough = ["--agent-model", "openai/lightning", "--agent-api-base", "http://vllm/v1"]
    passthrough += ["--sandbox-python", "/opt/sbx/bin/python"]
    with httpx.Client() as client:
        checks = evaluate.preflight_checks(passthrough, ["http://tuft:10610", "http://tuft:10611"], client)
    assert steps(checks) == ["gpus", "proc", "sandbox", "vllm", "tuft", "tuft", "hub"]


def test_evaluate_skips_vllm_for_a_scripted_agent_and_the_jail_in_local_mode():
    passthrough = ["--agent-model", "scripted-starter", "--sandbox-python", "/opt/sbx/bin/python", "--local"]
    with httpx.Client() as client:
        checks = evaluate.preflight_checks(passthrough, ["http://tuft:10610"], client)
    assert steps(checks) == ["gpus", "tuft", "hub"]


def jail(returncode: int, stderr: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess([], returncode, "", stderr)


def test_ensure_full_proc_leaves_a_working_jail_alone(monkeypatch):
    mounts = []
    monkeypatch.setattr(sandbox, "_probe_jail", lambda: jail(0))
    monkeypatch.setattr(sandbox.subprocess, "run", lambda *a, **k: mounts.append(a) or jail(0))
    assert sandbox.ensure_full_proc() == "a jail mounts /proc as is"
    assert mounts == []


def test_ensure_full_proc_mounts_a_clean_proc_when_the_jail_needs_one(monkeypatch, tmp_path):
    probes = iter([jail(1, "bwrap: Can't mount proc on /newroot/proc"), jail(0)])
    mounts = []
    monkeypatch.setattr(sandbox, "FULL_PROC", tmp_path / "fullproc")
    monkeypatch.setattr(sandbox, "_probe_jail", lambda: next(probes))
    monkeypatch.setattr(sandbox.subprocess, "run", lambda command, **k: mounts.append(command) or jail(0))
    assert "mounted a clean proc" in sandbox.ensure_full_proc()
    assert mounts == [["mount", "-t", "proc", "proc", str(tmp_path / "fullproc")]]


def test_ensure_full_proc_says_what_the_container_needs_when_the_mount_does_not_help(monkeypatch, tmp_path):
    monkeypatch.setattr(sandbox, "FULL_PROC", tmp_path / "fullproc")
    monkeypatch.setattr(sandbox, "_probe_jail", lambda: jail(1, "bwrap: loopback: Failed RTM_NEWADDR"))
    monkeypatch.setattr(sandbox.subprocess, "run", lambda *a, **k: jail(32, "mount: permission denied"))
    with pytest.raises(RuntimeError, match="RTM_NEWADDR.*permission denied.*--cap-add SYS_ADMIN"):
        sandbox.ensure_full_proc()


def test_the_key_check_puts_the_broker_key_back(monkeypatch):
    monkeypatch.setenv("TUFT_API_KEY", "tml-real")
    with check_sandbox._environ_value("TUFT_API_KEY", "pbcheck-fake"):
        assert os.environ["TUFT_API_KEY"] == "pbcheck-fake"
    assert os.environ["TUFT_API_KEY"] == "tml-real"
    monkeypatch.delenv("TUFT_API_KEY")
    with check_sandbox._environ_value("TUFT_API_KEY", "pbcheck-fake"):
        pass
    assert "TUFT_API_KEY" not in os.environ


@pytest.mark.skipif(not Path("/proc/self/cmdline").exists(), reason="needs Linux /proc")
def test_leftover_processes_are_found_by_command_line():
    marker = "sleep 123.456"
    child = subprocess.Popen([sys.executable, "-c", f"import time; time.sleep(30)  # {marker}"])
    try:
        assert any(marker in line for line in check_sandbox._processes_running(marker))
    finally:
        child.kill()
        child.wait()
    assert check_sandbox._processes_running(marker) == []
