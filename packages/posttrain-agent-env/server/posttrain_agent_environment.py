"""An OpenEnv environment in which an agent post-trains a small model through a metered training API.

One `terminal` tool runs a shell command in the episode's sandbox (bwrap: no network, read-only system). The
agent trains the small model through the Tinker API of a TuFT server, which it reaches only through a broker
that holds the real key and meters optimizer steps, sampled sequences and training runs; it checks progress
with `dev_eval` and hands in a checkpoint with `submit`. The hidden split and its grader never enter the sandbox.
When the agent runs `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` (or time runs out) the episode ends and the
reward is the hidden-split accuracy of the last submission minus the base model's, less a retention penalty if
it lost accuracy on an unrelated control set.

Operator settings (environment variables, never set by the agent):
    PB_TUFT_URL, PB_TUFT_API_KEY   the TuFT server and its key
    PB_SANDBOX_PYTHON             the sandbox's Python (posttrain_broker/episode/sandbox-requirements.txt)
    PB_HF_HOME                    an HF cache holding the small model's tokenizer (the sandbox is offline)
    PB_SANDBOX                    `bwrap` (default) or `local` (no isolation; development only, one session)
"""

from __future__ import annotations

import json
import os
from dataclasses import fields, replace
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastmcp import FastMCP
from openenv.core.env_server.mcp_environment import MCPEnvironment
from openenv.core.env_server.types import Action, Observation
from posttrain_broker.episode.broker import Budget
from posttrain_broker.episode.session import EpisodeSession, Infrastructure, SessionConfig

try:
    from ..models import PosttrainAgentState
except ImportError:  # pragma: no cover
    from models import PosttrainAgentState

_BUDGET_FIELDS = {f.name for f in fields(Budget)}
SCORING_MARGIN_S = 1200.0  # scoring the base model and the submission on the hidden split at the end
_CONFIG_FIELDS = {f.name for f in fields(SessionConfig)} - {"budget"}


def infrastructure_from_env() -> Infrastructure:
    hf_home = os.environ.get("PB_HF_HOME")
    return Infrastructure(
        tuft_url=os.environ["PB_TUFT_URL"],
        tuft_api_key=os.environ["PB_TUFT_API_KEY"],
        sandbox_python=Path(os.environ["PB_SANDBOX_PYTHON"]),
        hf_home=Path(hf_home) if hf_home else None,
        sandbox=os.environ.get("PB_SANDBOX", "bwrap"),  # type: ignore[arg-type]
    )


def session_config(**kwargs: Any) -> SessionConfig:
    """Build a `SessionConfig` from `reset` keyword arguments; budget fields may be given flat or as `budget`."""
    budget_args = dict(kwargs.pop("budget", None) or {})
    budget_args |= {k: kwargs.pop(k) for k in list(kwargs) if k in _BUDGET_FIELDS}
    unknown = set(budget_args) - _BUDGET_FIELDS
    if unknown:
        raise ValueError(f"unknown budget fields: {sorted(unknown)}")
    config_args = {k: v for k, v in kwargs.items() if k in _CONFIG_FIELDS}
    if config_args.get("hidden_tiers") is not None:
        config_args["hidden_tiers"] = tuple(config_args["hidden_tiers"])
    if "task" not in config_args:
        raise ValueError("reset needs a task, e.g. reset(task='string_transform', tier=1)")
    return replace(SessionConfig(**config_args), budget=Budget(**budget_args))


def _format(output: dict[str, Any]) -> str:
    text = output.get("output", "")
    if output.get("exception_info"):
        text = f"{output['exception_info']}\n{text}"
    return f"returncode: {output.get('returncode')}\n{text}"


class PosttrainAgentEnvironment(MCPEnvironment):
    """One `EpisodeSession` per episode, driven through a single `terminal` tool."""

    SUPPORTS_CONCURRENT_SESSIONS = os.environ.get("PB_SANDBOX", "bwrap") == "bwrap"

    def __init__(self, session_factory=EpisodeSession, infrastructure=infrastructure_from_env):
        self._session_factory = session_factory
        self._infrastructure = infrastructure
        self._session: EpisodeSession | None = None
        self._state = PosttrainAgentState(episode_id=str(uuid4()), step_count=0)

        mcp = FastMCP("posttrain_agent_env")

        @mcp.tool
        def terminal(command: str) -> str:
            """Run one shell command in the episode's sandbox and return its output.

            Every command runs in a fresh shell in the workspace with no network; TuFT and the broker are reachable
            on 127.0.0.1. Run `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` on its own to end the episode; the last
            `submit` is then scored on the hidden split.

            Args:
                command: The shell command to run.
            """
            if self._session is None:
                return "Error: environment not reset. Call reset(task=...) first."
            if not command.strip():
                return "Error: command is required."
            output = self._session.run(command)
            self._state.commands += 1
            if output["ended"]:
                self._end()
                return f"{output['output']}\nResult: {json.dumps(self._state.result)}"
            self._state.usage = self._session.state.meter.status()
            return _format(output)

        super().__init__(mcp)

    def _end(self) -> None:
        if self._session is None or self._state.result is not None:
            return
        self._state.result = self._session.finish()
        self._state.usage = self._state.result["usage"]
        self._state.ended = True

    def reset(self, seed: int | None = None, episode_id: str | None = None, **kwargs: Any) -> Observation:
        """Start an episode: `reset(task=..., tier=..., hidden_tiers=..., optim_steps=..., wall_seconds=...)`."""
        self.close()
        if seed is not None:
            kwargs.setdefault("seed", seed)
        self._state = PosttrainAgentState(episode_id=episode_id or str(uuid4()), step_count=0)
        try:
            config = session_config(**kwargs)
            self._session = self._session_factory(config, self._infrastructure())
        except Exception as error:  # reported to the caller as data
            self._state.last_error = f"{type(error).__name__}: {error}"
            return Observation(done=True, reward=None, metadata={"status": "error", "error": self._state.last_error})
        self._state.task = config.task
        self._state.tier = config.tier
        return Observation(
            done=False,
            reward=None,
            metadata={"status": "ready", "task": self._session.task_text, "tools": ["terminal"]},
        )

    def _step_impl(self, action: Action, timeout_s: float | None = None, **_: Any) -> Observation:
        return Observation(
            done=False,
            reward=None,
            metadata={"error": f"Unknown action type {type(action).__name__}; use CallToolAction or ListToolsAction."},
        )

    def _tool_timeout(self, timeout_s: float | None) -> float | None:
        """A command may run for the episode's command timeout, and the last one also scores the hidden split.

        Without this, OpenEnv's 30 s default for a tool call cuts off every training command.
        """
        if timeout_s is not None or self._session is None:
            return timeout_s
        return self._session.config.command_timeout + SCORING_MARGIN_S

    def _finalize(self, obs: Observation) -> Observation:
        if self._state.result is not None:
            obs.done = True
            obs.reward = self._state.result["reward"]
        return obs

    def step(self, action: Action, timeout_s: float | None = None, **kwargs: Any) -> Observation:
        self._state.step_count += 1
        return self._finalize(super().step(action, timeout_s=self._tool_timeout(timeout_s), **kwargs))

    async def step_async(self, action: Action, timeout_s: float | None = None, **kwargs: Any) -> Observation:
        self._state.step_count += 1
        return self._finalize(await super().step_async(action, timeout_s=self._tool_timeout(timeout_s), **kwargs))

    @property
    def state(self) -> PosttrainAgentState:
        return self._state

    def close(self) -> None:
        if self._session is not None:
            self._session.close_services()
            self._session = None
