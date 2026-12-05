"""State of a posttrain_agent_env episode."""

from __future__ import annotations

from typing import Any

from openenv.core.env_server.types import State
from pydantic import Field


class PosttrainAgentState(State):
    """Per-session state: the episode's task, its usage, and the result once it has ended."""

    task: str | None = None
    tier: int | None = None
    commands: int = 0
    ended: bool = False
    usage: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] | None = None
    last_error: str | None = None
