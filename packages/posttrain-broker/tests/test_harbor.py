"""The Harbor packaging (`posttrain_broker.harbor`) against the judged path it reuses.

The sidecar tests need only this package. The export and agent tests import `modal` (remote.py) and `harbor`, which
are not dependencies of this package; they are skipped where those are not installed.
"""

import asyncio
import json
import os
import shutil
import tempfile
import threading
import tomllib
from pathlib import Path

import pytest
import yaml
from posttrain_broker.episode import run as run_module
from posttrain_broker.episode import session as session_module
from posttrain_broker.episode.broker import UnixHTTPServer
from posttrain_broker.episode.sandbox import COMMAND_MEMORY_MB
from posttrain_broker.episode.session import budget_line
from posttrain_broker.episode.settings import SETTINGS
from posttrain_broker.harbor import pbctl, sidecar


@pytest.fixture
def short_dir():
    path = tempfile.mkdtemp(prefix="pbh-", dir="/tmp")
    try:
        yield Path(path)
    finally:
        shutil.rmtree(path, ignore_errors=True)


@pytest.mark.parametrize("setting", sorted(SETTINGS))
def test_the_sidecar_builds_the_episode_run_py_builds_for_a_judged_episode(setting, tmp_path, monkeypatch):
    """evaluate.py runs `run.py --setting S --seed N` with run.py's defaults; the sidecar must build that config."""
    captured = {}

    class Stop(Exception):
        pass

    def capture(config, infra, root=None):
        captured["config"] = config
        raise Stop

    monkeypatch.setattr(run_module, "EpisodeSession", capture)
    monkeypatch.setenv("TUFT_API_KEY", "tml-test-key-0123456789")
    argv = ["run.py", "--setting", setting, "--seed", "31001", "--out", str(tmp_path / "ep")]
    monkeypatch.setattr("sys.argv", [*argv, "--sandbox-python", "/x/python", "--agent-model", "scripted"])
    monkeypatch.setattr(run_module, "finish_failed", lambda *a: (_ for _ in ()).throw(Stop()))
    with pytest.raises(Stop):
        run_module.main()
    assert sidecar.session_config(setting, 31001) == captured["config"]


def test_task_md_states_the_memory_limit_the_commands_run_under(short_dir):
    text = sidecar.task_text("kk_shift", 31001, short_dir / "episode")
    with sidecar.dry_scoring():
        session = sidecar.make_session("kk_shift", 31001, "http://tuft.invalid", "dry", short_dir / "e2")
    try:
        assert session.spec.command_memory_mb == COMMAND_MEMORY_MB
        assert session.task_text == text
        assert f"{COMMAND_MEMORY_MB // 1024} GB" in text or str(COMMAND_MEMORY_MB) in text
    finally:
        session.close_services()


def test_dry_scoring_restores_the_real_scorer(short_dir):
    before = session_module.Scorer, session_module.tinker
    sidecar.task_text("cd_t1", 31002, short_dir / "episode")
    assert (session_module.Scorer, session_module.tinker) == before


def test_control_socket_starts_once_reports_the_budget_line_and_scores(short_dir):
    with sidecar.dry_scoring():
        session = sidecar.make_session("kk_shift", 31001, "http://tuft.invalid", "dry", short_dir / "episode")
    control = sidecar.Control(session, short_dir / "result.json")
    path = short_dir / "control.sock"
    server = UnixHTTPServer(str(path), sidecar.control_handler(control))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        assert pbctl.call("POST", "/start", str(path))["started"]
        first = session.started
        pbctl.call("POST", "/start", str(path))
        assert session.started == first  # the clock starts once
        line = pbctl.call("GET", "/status", str(path))["line"]
        remaining = session.state.meter.status()["remaining"]
        assert line == budget_line(session.seconds_left(), session.config.budget, remaining)
        assert line.startswith("[left] time ")
        reward_file = short_dir / "reward.json"
        pbctl.main(["finish", "--socket", str(path), "--reward-json", str(reward_file)])
        assert json.loads(reward_file.read_text()) == {
            "reward": 0.0,
            "uplift": 0.0,
            "retention_penalty": 0.0,
            "submitted": 0.0,
        }
        assert json.loads((short_dir / "result.json").read_text())["harness"] == "harbor"
    finally:
        server.shutdown()
        server.server_close()


def test_publish_workspace_copies_into_an_existing_volume(tmp_path):
    source = tmp_path / "src"
    (source / "bin").mkdir(parents=True)
    (source / "TASK.md").write_text("task")
    (source / "bin" / "submit").write_text("#!/bin/sh")
    target = tmp_path / "volume"
    (target / "old").mkdir(parents=True)
    (target / "old" / "leftover.txt").write_text("previous episode")
    (target / "stale.txt").write_text("previous episode")
    sidecar.publish_workspace(source, target, uid=os.getuid(), gid=os.getgid())
    assert (target / "TASK.md").read_text() == "task"
    assert (target / "bin" / "submit").exists()
    assert sorted(p.name for p in target.iterdir()) == ["TASK.md", "bin"]  # an earlier run's files are gone


def test_reward_numbers_are_numbers_with_reward_first():
    numbers = pbctl.reward_numbers({"reward": -0.1, "uplift": 0.05, "retention_penalty": 0.15, "submissions": [{}]})
    assert list(numbers)[0] == "reward"
    assert numbers == {"reward": -0.1, "uplift": 0.05, "retention_penalty": 0.15, "submitted": 1.0}


# --- export and agent: need modal (remote.py) and harbor ---


def test_sidecar_constants_match_the_judged_sandbox():
    remote = pytest.importorskip("posttrain_broker.episode.remote")
    assert (sidecar.AGENT_UID, sidecar.SBX_PYTHON) == (remote.AGENT_UID, remote.SBX_PYTHON)


@pytest.fixture(scope="module")
def exported():
    pytest.importorskip("modal")
    pytest.importorskip("harbor")
    from posttrain_broker.harbor import export  # noqa: PLC0415  (needs modal and harbor)

    out = Path(tempfile.mkdtemp(prefix="pbx-"))
    wheel = out / "posttrain_broker-0.1.0-py3-none-any.whl"
    wheel.write_bytes(b"stand-in")
    locks = {name: out / f"{name}.txt" for name in ("sandbox", "broker")}
    for path in locks.values():
        path.write_text("stand-in==1\n")
    task = export.write_task(out / "tasks", "kk_cap", 31001, wheel, locks, None, "test")
    yield export, task
    shutil.rmtree(out, ignore_errors=True)


def test_exported_task_is_the_setting_and_seed(exported):
    export, task = exported
    config = tomllib.loads((task / "task.toml").read_text())
    assert config["metadata"]["setting"] == "kk_cap" and config["metadata"]["seed"] == 31001
    assert config["agent"]["user"] == export.AGENT_USER and config["verifier"]["user"] == "root"
    assert config["agent"]["network_mode"] == "no-network"
    with tempfile.TemporaryDirectory(prefix="pbt-", dir="/tmp") as tmp:
        assert (task / "instruction.md").read_text() == sidecar.task_text("kk_cap", 31001, Path(tmp) / "e")
    compose = yaml.safe_load((task / "environment" / "docker-compose.yaml").read_text())
    broker_env = compose["services"]["broker"]["environment"]
    assert broker_env["PB_SETTING"] == "kk_cap" and broker_env["PB_SEED"] == "31001"
    assert broker_env["TUFT_API_KEY"] == "${PB_TUFT_API_KEY:-}"  # from the host, at run time, to the sidecar only
    assert "environment" not in compose["services"]["main"]
    assert "env" not in config.get("environment", {})  # Harbor would put [environment].env into `main`


def test_tuft_host_goes_on_both_phases_allowlists(exported):
    export, _ = exported
    config = tomllib.loads(export.task_toml("cd_t1", 31001, "tuft.example.modal.run", "test"))
    for phase in ("agent", "verifier"):
        assert config[phase]["network_mode"] == "allowlist"
        assert config[phase]["allowed_hosts"] == ["tuft.example.modal.run"]


def test_the_agents_image_gets_no_task_generators(exported):
    _, task = exported
    files = {p.name for p in (task / "environment").iterdir() if p.is_file()}
    assert files == {
        "Dockerfile",
        "docker-compose.yaml",
        "sandbox-requirements.txt",
        "sandbox-lock.txt",
        "bridge.py",
        "pbctl.py",
    }
    requirements = (task / "environment" / "sandbox-requirements.txt").read_text()
    assert "reasoning" not in requirements.split("\n", 2)[-1] and "posttrain" not in requirements.split("\n", 2)[-1]


def test_oracle_runs_the_fixed_procedures_commands(exported):
    from posttrain_broker.episode.procedure import PROC_SAMPLES_COMMANDS  # noqa: PLC0415  (needs modal and harbor)

    _, task = exported
    solve = (task / "solution" / "solve.sh").read_text()
    assert solve.count("timeout --signal=KILL 600 setsid env -i ") == len(PROC_SAMPLES_COMMANDS)
    assert "TINKER_API_KEY=tml-sandbox" in solve and "ulimit -v 8388608" in solve


class FakeHarborEnvironment:
    """Records what the agent asks Harbor to run, and answers each script from `answer`."""

    def __init__(self, answer):
        self.calls = []
        self.answer = answer

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        from harbor.environments.base import ExecResult  # noqa: PLC0415  (needs modal and harbor)

        self.calls.append({"command": command, "user": user, "timeout": timeout_sec})
        return ExecResult(stdout=self.answer(command), stderr="", return_code=0)


@pytest.fixture
def harbor_agent(tmp_path):
    pytest.importorskip("modal")
    pytest.importorskip("harbor")
    from posttrain_broker.harbor.agent import EpisodeAgent  # noqa: PLC0415  (needs modal and harbor)

    return EpisodeAgent(
        tmp_path / "logs",
        "nvidia/lightning",
        api_base="http://127.0.0.1:9/v1",
        api_key="sk-capture-session-0123456789abcdef",
    )


def test_commands_run_as_the_judged_sandbox_runs_them(harbor_agent, tmp_path):
    from posttrain_broker.episode.remote import AGENT_UID  # noqa: PLC0415  (needs modal and harbor)

    env = FakeHarborEnvironment(lambda command: "hello\n" if "echo hello" in command else "[left] time 29 min 59 s")

    async def go():
        agent, _ = harbor_agent.build(env, asyncio.get_running_loop(), tmp_path / "t.json")
        return await asyncio.to_thread(agent.env.execute, {"command": "echo hello"})

    output = asyncio.run(go())
    script = env.calls[0]["command"]
    assert env.calls[0]["user"] == "root"
    assert f"setpriv --reuid={AGENT_UID} --regid={AGENT_UID} --clear-groups" in script
    assert f"pkill -KILL -u {AGENT_UID}" in script and "ulimit -v 8388608" in script
    assert "cd /workspace" in script and "TINKER_API_KEY=tml-sandbox" in script
    assert "pbctl.py status" in env.calls[1]["command"]
    assert output["output"] == "hello\n\n[left] time 29 min 59 s"


def test_the_agent_is_run_py_s_agent_with_its_own_key(harbor_agent, tmp_path):
    env = FakeHarborEnvironment(lambda command: "")

    async def go():
        return harbor_agent.build(env, asyncio.get_running_loop(), tmp_path / "t.json")[0]

    agent = asyncio.run(go())
    reference = run_module.make_agent(
        "openai/nvidia/lightning",
        "http://127.0.0.1:9/v1",
        agent.env,
        tmp_path / "r.json",
        {"step_limit": 60, "wall_time_limit_seconds": 1800},
        max_tokens=run_module.AGENT_MAX_TOKENS,  # what run.main passes without a provider (agent_endpoint)
    )
    assert agent.model.config.model_dump() == reference.model.config.model_dump()
    assert agent.config.model_dump() == {**reference.config.model_dump(), "output_path": tmp_path / "t.json"}
    assert isinstance(agent.model, run_module.KeyFromEnvTextModel)
    assert (
        type(agent.model).api_key == "sk-capture-session-0123456789abcdef"
        and run_module.KeyFromEnvTextModel.api_key != "sk-capture-session-0123456789abcdef"
    )
    assert "sk-capture-session-0123456789abcdef" in agent.env.secrets
