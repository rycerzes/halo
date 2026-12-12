"""Our episode agent as a host-side Harbor agent: `--agent-import-path posttrain_broker.harbor.agent:EpisodeAgent`
in `harbor run`, `--harness posttrain_broker.harbor.agent:EpisodeAgent` in `openenv harbor rollout`.

Host-side, like the judged path: the agent loop and its model calls run in this process, and only the commands reach
the task's sandbox, so the model's key never enters it and the sandbox needs no outbound network. The loop is
`run.make_agent` (mini-swe-agent 2.4.6 with our `agent.yaml`, Lightning's sampling settings, the 16,384-token reply
cap, history trimming and the action-block repair of `KeyFromEnvTextModel`), every observation passes through
`BudgetedEnvironment` (the "[left]" line, secrets blanked), and each command runs as `RemoteSandbox.execute` runs it
in the judged Modal sandbox: as the unprivileged user, with only the workspace's variables and the memory caps, every
process of that user killed and /tmp emptied when it ends. Harbor's `environment.exec` carries the script where
Modal's `sandbox.exec` did.

The model's endpoint: OpenEnv passes `api_base` (its capture proxy) and `api_key` (a capture session id). For
`harbor run`, give `api_base` and put the key in the variable named by `api_key_env` (default AGENT_API_KEY), or give
`agent_provider` (a `providers.py` name, its key in that provider's variable): a key passed as a kwarg is saved in
Harbor's config.json. `model_name` is the served model id; "openai/" is prefixed for LiteLLM unless present. A name
from `run.SCRIPTED` (e.g. `scripted-proc-samples`) runs that fixed command list with no model, for parity checks.
"""

import asyncio
import json
import os
import shlex
import uuid
from pathlib import Path
from typing import Any

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from posttrain_broker.episode.remote import ModalSandboxEnvironment, RemoteSandbox
from posttrain_broker.episode.run import (
    HISTORY_CHARS,
    SCRIPTED,
    agent_endpoint,
    arg_parser,
    harness_version,
    make_agent,
    token_usage,
)
from posttrain_broker.episode.session import BudgetedEnvironment

WORKSPACE = Path("/workspace")
PBCTL = "python3 -I /opt/pb/pbctl.py"
NAME = "posttrain-episode-agent"


class _Process:
    """What `remote._run` reads from a Modal process: `stdout.read()` and `wait()`."""

    def __init__(self, output: bytes, code: int):
        self.stdout = self
        self._output = output
        self._code = code

    def read(self) -> bytes:
        return self._output

    def wait(self) -> int:
        return self._code


class _HarborExec:
    """Stands in for a Modal sandbox under `RemoteSandbox.execute`: runs `bash -c <script>` as root in the task's
    `main` container through Harbor, from the agent's worker thread."""

    def __init__(self, environment: BaseEnvironment, loop: asyncio.AbstractEventLoop):
        self.environment = environment
        self.loop = loop

    def exec(self, *argv: str, timeout: int = 120, text: bool = False) -> _Process:
        command = " ".join(shlex.quote(a) for a in argv)
        future = asyncio.run_coroutine_threadsafe(
            self.environment.exec(command=command, timeout_sec=int(timeout), user="root"), self.loop
        )
        result = future.result()
        output = (result.stdout or "") + (result.stderr or "")
        return _Process(output.encode(), result.return_code)


class HarborSandbox:
    """`RemoteSandbox`'s command runner over Harbor: the judged sandbox's per-command rules, unchanged."""

    execute = RemoteSandbox.execute

    def __init__(self, environment: BaseEnvironment, loop: asyncio.AbstractEventLoop, workspace: Path = WORKSPACE):
        self.sandbox = _HarborExec(environment, loop)
        self.workspace = workspace

    def run_as_root(self, script: str, timeout: int = 120) -> tuple[int, str]:
        process = self.sandbox.exec("bash", "-c", script, timeout=timeout)
        return process.wait(), process.read().decode("utf-8", errors="replace")

    def close(self) -> None:
        """The workspace stays in the task's volume; Harbor collects it as an artifact."""


def litellm_model(model_name: str) -> str:
    if model_name in SCRIPTED or model_name.startswith("openai/"):
        return model_name
    return f"openai/{model_name}"


class EpisodeAgent(BaseAgent):
    """See the module docstring."""

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        *args: Any,
        api_base: str | None = None,
        api_key: str | None = None,
        api_key_env: str = "AGENT_API_KEY",
        agent_provider: str | None = None,
        max_tokens: int | None = None,
        history_chars: int = HISTORY_CHARS,
        **kwargs: Any,
    ):
        super().__init__(logs_dir, model_name, *args, **kwargs)
        self.api_base = api_base or ""
        self._api_key = api_key
        self.api_key_env = api_key_env
        self.agent_provider = agent_provider
        self.max_tokens = max_tokens
        self.history_chars = history_chars
        defaults = arg_parser().parse_args(["--out", "-", "--sandbox-python", "-", "--agent-model", "-"])
        self.limits = {"step_limit": defaults.step_limit, "wall_time_limit_seconds": defaults.wall_seconds}
        self.command_timeout = defaults.command_timeout
        self.command_memory_mb = defaults.command_memory_mb
        self.base_model = defaults.base_model

    @staticmethod
    def name() -> str:
        return NAME

    def version(self) -> str:
        return json.dumps(harness_version(), sort_keys=True)

    async def setup(self, environment: BaseEnvironment) -> None:
        """Nothing to install: the loop runs here. Wait for the bridge `main` starts, as the relay's ready file."""
        result = await environment.exec(
            command="for _ in $(seq 300); do (exec 3<>/dev/tcp/127.0.0.1/18611) 2>/dev/null && exit 0; sleep 0.1; "
            "done; exit 1",
            user="root",
            timeout_sec=60,
        )
        if result.return_code != 0:
            raise RuntimeError("the broker bridge in the task container did not come up")

    def _endpoint(self) -> tuple[str, int | None, str]:
        if self.agent_provider:
            api_base, max_tokens, key = agent_endpoint(self.agent_provider, self.api_base, self.max_tokens, os.environ)
            return api_base, max_tokens, key or ""
        api_base, max_tokens, _ = agent_endpoint(None, self.api_base, self.max_tokens, os.environ)
        return api_base, max_tokens, self._api_key or os.environ.get(self.api_key_env, "")

    def build(self, environment: BaseEnvironment, loop: asyncio.AbstractEventLoop, trajectory: Path):
        """The mini-swe-agent agent `run.py` builds, over this task's sandbox; also returns the sandbox."""
        model = litellm_model(self.model_name or "")
        api_base, max_tokens, key = self._endpoint()
        sandbox = HarborSandbox(environment, loop)
        inner = ModalSandboxEnvironment(
            remote=sandbox,
            workspace=WORKSPACE,
            base_model=self.base_model,
            timeout=self.command_timeout,
            memory_mb=self.command_memory_mb,
        )

        def status() -> str:
            code, out = sandbox.run_as_root(f"{PBCTL} status", timeout=60)
            return out if code == 0 else "[left] (status unavailable)"

        budgeted = BudgetedEnvironment(inner, status, (key,) if key else ())
        agent = make_agent(model, api_base, budgeted, trajectory, self.limits, self.history_chars, max_tokens)
        if model not in SCRIPTED:
            # `KeyFromEnvTextModel` reads its key from a class attribute; a subclass per agent keeps concurrent
            # rollouts in one process (OpenEnv's server) from sharing one.
            agent.model.__class__ = type("EpisodeKeyedModel", (type(agent.model),), {"api_key": key})
        return agent, sandbox

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        loop = asyncio.get_running_loop()
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        trajectory = self.logs_dir / "mini-swe-agent.trajectory.json"
        agent, sandbox = self.build(environment, loop, trajectory)
        code, task_md = await asyncio.to_thread(sandbox.run_as_root, f"cat {WORKSPACE}/TASK.md", 60)
        if code != 0 or task_md != instruction:
            raise RuntimeError("instruction.md differs from the TASK.md the broker built for this setting and seed")
        await asyncio.to_thread(sandbox.run_as_root, f"{PBCTL} start", 60)
        exit_info, failure = {}, None
        try:
            exit_info = await asyncio.to_thread(agent.run, task=instruction)
        except Exception as error:  # noqa: BLE001  (scored as the episode stood, as run.py does)
            failure = f"{type(error).__name__}: {error}"[:2000]
            exit_info = {"exit_status": "Crashed"}
        finally:
            await asyncio.to_thread(agent.save, trajectory)
        usage = token_usage(agent)
        context.n_input_tokens = usage["prompt"]
        context.n_cache_tokens = usage["cached_prompt"]
        context.n_output_tokens = usage["completion"]
        context.metadata = {"exit_status": exit_info.get("exit_status"), "failure": failure, "tokens": usage}
        self._write_atif(trajectory)

    def _write_atif(self, trajectory: Path) -> None:
        from harbor.agents.installed.mini_swe_agent import convert_and_save_trajectory  # noqa: PLC0415

        if trajectory.exists():
            convert_and_save_trajectory(
                trajectory, self.logs_dir / "trajectory.json", self.session_id or str(uuid.uuid4())
            )
