from __future__ import annotations

from types import SimpleNamespace

import pytest
from minisweagent.exceptions import Submitted
from openenv.core.env_server.mcp_environment import MCPEnvironment
from openenv.core.env_server.mcp_types import CallToolAction, ListToolsAction
from posttrain_agent_env import PosttrainAgentEnv
from posttrain_agent_env.harness import OpenEnvTerminal, tool_text
from posttrain_agent_env.server.posttrain_agent_environment import PosttrainAgentEnvironment, session_config
from posttrain_broker.episode.broker import Budget


class FakeSession:
    def __init__(self, config, infra):
        self.config = config
        self.infra = infra
        self.commands: list[str] = []
        self.finished = False
        self.closed = False
        self.state = SimpleNamespace(meter=SimpleNamespace(status=lambda: {"used": {"optim_steps": 1}}))

    @property
    def task_text(self) -> str:
        return f"# Your job\n{self.config.task}"

    def run(self, command: str) -> dict:
        self.commands.append(command)
        if command.strip() == "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT":
            return {"output": "Episode ended.", "returncode": 0, "exception_info": "", "ended": True}
        return {"output": f"ran {command}", "returncode": 0, "exception_info": "", "ended": False}

    def finish(self, extra=None) -> dict:
        self.finished = True
        return {"uplift": 0.25, "retention_penalty": 0.05, "reward": 0.2, "usage": {"used": {"optim_steps": 3}}}

    def close_services(self) -> None:
        self.closed = True


@pytest.fixture
def env():
    made = []

    def factory(config, infra):
        made.append(FakeSession(config, infra))
        return made[-1]

    environment = PosttrainAgentEnvironment(session_factory=factory, infrastructure=lambda: "infra")
    environment.made = made
    return environment


def _call(env, command: str):
    return env.step(CallToolAction(tool_name="terminal", arguments={"command": command}))


def test_lists_only_the_terminal_tool(env):
    assert [tool.name for tool in env.step(ListToolsAction()).tools] == ["terminal"]


def test_reset_needs_a_task_and_reports_errors_as_data(env):
    obs = env.reset()
    assert obs.done is True
    assert "needs a task" in obs.metadata["error"]


def test_reset_builds_the_session_from_flat_and_nested_budget_fields(env):
    obs = env.reset(task="string_transform", tier=1, hidden_tiers=[1, 2], optim_steps=10, budget={"dev_evals": 3})
    assert obs.done is False
    assert obs.metadata["task"].endswith("string_transform")
    config = env.made[0].config
    assert (config.tier, config.hidden_tiers) == (1, (1, 2))
    assert (config.budget.optim_steps, config.budget.dev_evals) == (10, 3)
    assert env.made[0].infra == "infra"


def test_unknown_budget_fields_are_refused():
    with pytest.raises(ValueError, match="unknown budget"):
        session_config(task="t", budget={"gpu_hours": 5})
    assert session_config(task="t", wall_seconds=60).budget == Budget(wall_seconds=60)


def test_commands_run_in_the_session_until_the_submit_marker_ends_with_the_penalised_uplift_as_reward(env):
    env.reset(task="string_transform", tier=1)
    first = _call(env, "ls")
    assert first.done is False
    assert "returncode: 0\nran ls" in tool_text(first.result)
    last = _call(env, "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")
    assert last.done is True
    assert last.reward == 0.2
    assert env.made[0].finished
    assert env.state.ended and env.state.result["uplift"] == 0.25 and env.state.commands == 2


def test_terminal_before_reset_is_an_error_not_a_crash(env):
    assert "not reset" in tool_text(_call(env, "ls").result)


def test_reset_closes_the_previous_session(env):
    env.reset(task="string_transform")
    env.reset(task="rg_countdown", tier=1)
    assert env.made[0].closed and not env.made[1].closed


class _FakeClient:
    """Stands in for the sync client: returns StepResult-like objects from the environment."""

    def __init__(self, environment):
        self.environment = environment

    def step(self, action):
        obs = self.environment.step(action)
        return SimpleNamespace(observation=obs, done=obs.done, reward=obs.reward)


def test_minisweagent_adapter_maps_output_and_raises_submitted_at_the_end(env):
    env.reset(task="string_transform", tier=1)
    terminal = OpenEnvTerminal(_FakeClient(env))
    assert terminal.execute({"command": "pwd"}) == {"output": "ran pwd", "returncode": 0, "exception_info": ""}
    with pytest.raises(Submitted):
        terminal.execute({"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"})
    assert terminal.reward == 0.2


def test_tool_calls_get_the_command_timeout_not_openenvs_30_s(env, monkeypatch):
    seen = []
    original = MCPEnvironment.step

    def spy(self, action, timeout_s=None, **kwargs):
        seen.append(timeout_s)
        return original(self, action, timeout_s=timeout_s, **kwargs)

    monkeypatch.setattr(MCPEnvironment, "step", spy)
    env.reset(task="string_transform", command_timeout=900)
    _call(env, "ls")
    env.step(CallToolAction(tool_name="terminal", arguments={"command": "ls"}), timeout_s=5)
    assert seen == [900 + 1200.0, 5]


def test_client_waits_long_enough_for_a_training_command():
    assert PosttrainAgentEnv(base_url="http://localhost:1")._message_timeout == 3600.0
