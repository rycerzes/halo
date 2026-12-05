"""Client for posttrain_agent_env."""

from typing import Any

from openenv.core.mcp_client import MCPToolClient


class PosttrainAgentEnv(MCPToolClient):
    """MCP client for the single `terminal` tool of posttrain_agent_env.

    Commands run for minutes (a training run) and the last one also scores the hidden split, so a message may
    take up to an hour, not the client's 60 s default.
    """

    def __init__(self, *args: Any, message_timeout_s: float = 3600.0, **kwargs: Any):
        super().__init__(*args, message_timeout_s=message_timeout_s, **kwargs)
