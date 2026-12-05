"""Client for posttrain_agent_env."""

from openenv.core.mcp_client import MCPToolClient


class PosttrainAgentEnv(MCPToolClient):
    """MCP client for the single `terminal` tool of posttrain_agent_env."""
