"""FastAPI app for posttrain_agent_env."""

from __future__ import annotations

import argparse
import os

import uvicorn
from openenv.core.env_server.http_server import create_app
from openenv.core.env_server.mcp_types import CallToolAction, CallToolObservation
from openenv.core.env_server.types import Observation

try:
    from ..models import PosttrainAgentState
    from .posttrain_agent_environment import PosttrainAgentEnvironment
except ImportError:  # pragma: no cover
    from models import PosttrainAgentState
    from server.posttrain_agent_environment import PosttrainAgentEnvironment

app = create_app(
    PosttrainAgentEnvironment,
    CallToolAction,
    CallToolObservation,
    env_name="posttrain_agent_env",
    state_cls=PosttrainAgentState,
    reset_observation_cls=Observation,
    max_concurrent_envs=int(os.getenv("MAX_CONCURRENT_ENVS", "4")),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
