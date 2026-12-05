"""Drive posttrain_agent_env with mini-swe-agent: its `terminal` tool becomes mini-swe-agent's bash environment.

    python -m posttrain_agent_env.harness --base-url http://localhost:8000 --task string_transform --tier 1 \\
        --agent-model openai/<model> --agent-api-base <url> --out trajectory.json

The agent sees exactly what it sees in-process (`posttrain_broker.episode.run`): mini-swe-agent's own prompts and
action format, with each action run through the environment. AGENT_API_KEY holds the agent model's key.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from minisweagent.exceptions import Submitted
from openenv.core.env_server.mcp_types import CallToolAction
from posttrain_broker.episode.run import make_agent

from .client import PosttrainAgentEnv

_RETURNCODE = re.compile(r"\Areturncode: (-?\d+|None)\n", re.DOTALL)


def tool_text(result: Any) -> str:
    """The text of an MCP tool result, as the client returns it (object, dict or plain value)."""
    if isinstance(result, dict):
        if result.get("content"):
            return "".join(part.get("text", "") for part in result["content"])
        if "data" in result:
            return str(result["data"])
    if getattr(result, "content", None):
        return "".join(getattr(part, "text", "") for part in result.content)
    if hasattr(result, "data"):
        return str(result.data)
    return "" if result is None else str(result)


class OpenEnvTerminal:
    """A mini-swe-agent environment whose commands run through posttrain_agent_env's `terminal` tool."""

    def __init__(self, env):
        self.env = env
        self.reward: float | None = None

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        step = self.env.step(CallToolAction(tool_name="terminal", arguments={"command": action.get("command", "")}))
        text = tool_text(step.observation.result)
        if step.observation.error is not None:
            return {"output": text, "returncode": -1, "exception_info": str(step.observation.error)}
        if step.done:
            self.reward = step.reward
            raise Submitted(
                {"role": "exit", "content": text, "extra": {"exit_status": "Submitted", "submission": text}}
            )
        match = _RETURNCODE.match(text)
        returncode = int(match.group(1)) if match and match.group(1) != "None" else -1
        return {"output": text[match.end() :] if match else text, "returncode": returncode, "exception_info": ""}

    def get_template_vars(self, **kwargs: Any) -> dict[str, Any]:
        return kwargs

    def serialize(self) -> dict:
        return {"info": {"config": {"environment_type": "openenv:posttrain_agent_env"}}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--tier", type=int, default=None)
    parser.add_argument("--reset", default="{}", help="more reset arguments as JSON, e.g. budget fields")
    parser.add_argument("--agent-model", required=True)
    parser.add_argument("--agent-api-base", default="")
    parser.add_argument("--step-limit", type=int, default=60)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    with PosttrainAgentEnv(base_url=args.base_url).sync() as env:
        reset = env.reset(task=args.task, tier=args.tier, **json.loads(args.reset))
        if reset.done:
            raise SystemExit(f"reset failed: {reset.observation.metadata}")
        terminal = OpenEnvTerminal(env)
        agent = make_agent(args.agent_model, args.agent_api_base, terminal, args.out, {"step_limit": args.step_limit})
        exit_info = agent.run(task=reset.observation.metadata["task"])
        print(json.dumps({"exit_status": exit_info.get("exit_status"), "reward": terminal.reward}))  # noqa: T201


if __name__ == "__main__":
    main()
