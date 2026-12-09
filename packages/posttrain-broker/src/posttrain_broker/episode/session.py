"""One episode's trusted side and sandbox, independent of who drives it.

`EpisodeSession` builds the workspace, starts the broker (metered TuFT proxy, `dev_eval`, `submit`) and the
sandbox, runs commands, and scores the last submission on the hidden split when the episode ends. The CLI runner
(`run.py`) drives it with mini-swe-agent in-process; the OpenEnv server drives it one tool call per step.
"""

import os
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import tinker
from minisweagent.exceptions import Submitted

from posttrain_broker.episode.broker import BrokerState, Budget, Meter, Servers
from posttrain_broker.episode.redaction import redact_value, secret_values
from posttrain_broker.episode.sandbox import COMMAND_MEMORY_MB, HostBridge, LocalBridgeEnvironment, SandboxEnvironment
from posttrain_broker.episode.workspace import EpisodeSpec, build
from posttrain_broker.inner_run import evaluate_sampler, evaluate_tiers
from posttrain_broker.tasks import SCREENABLE, TaskBase, kind_shifted

SUBMIT_MARKER = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
CONTROL_MAX_TOKENS = 512  # the control set is scored at the default length whatever the episode's cap
# Retention penalty: the control-set loss beyond the tolerance, capped. 0.07 is about 1.5 standard errors of one
# accuracy on 100 items at 0.71, so noise alone rarely costs anything; the 0.25 cap keeps a collapsed run from
# outweighing the uplift scale (typically 0-0.3). Comparable benchmarks floor or report retention separately; none
# subtracts it uncapped (notes model-switch-2026-12-05/05-reward-design-research.md).
CONTROL_TOLERANCE = 0.07
CONTROL_CAP = 0.25


def retention_penalty(
    base: float, final: float, tolerance: float = CONTROL_TOLERANCE, cap: float = CONTROL_CAP
) -> float:
    return min(cap, max(0.0, base - final - tolerance))


class Scorer:
    """Scores samplers on the dev split (at the episode tier) and the hidden split (possibly at shifted tiers)."""

    def __init__(
        self,
        service: tinker.ServiceClient,
        task: TaskBase,
        spec: EpisodeSpec,
        hidden_tiers: tuple[int | None, ...],
        hidden_items: int,
        max_tokens: int,
    ):
        self.service = service
        self.task = task
        self.spec = spec
        self.hidden_tiers = hidden_tiers
        self.hidden_items = hidden_items
        self.max_tokens = max_tokens
        self.tokenizer = service.create_sampling_client(base_model=spec.base_model).get_tokenizer()

    def _sampler(self, sampler_path: str | None):
        if sampler_path is None:
            return self.service.create_sampling_client(base_model=self.spec.base_model)
        return self.service.create_sampling_client(model_path=sampler_path)

    def _pooled_eval(self, sampler_path: str | None, split: str, count: int) -> dict:
        sampler = self._sampler(sampler_path)
        return asdict(
            evaluate_tiers(
                sampler, self.tokenizer, self.task, split, count, self.spec.seed, self.max_tokens, self.hidden_tiers
            )
        )

    def dev(self, sampler_path: str) -> dict:
        """Dev items come from the hidden split's tiers, so a capped `dev_eval` is how the agent can see a shift."""
        return self._pooled_eval(sampler_path, "dev", self.spec.dev_items)

    def hidden(self, sampler_path: str | None) -> dict:
        return self._pooled_eval(sampler_path, "hidden", self.hidden_items)

    def control(self, sampler_path: str | None, task: TaskBase, items: int, split: str = "hidden") -> dict:
        """Accuracy on a fixed set of unrelated items, to see what the submission forgot. The final score uses the
        control task's hidden split; `dev_eval` (with `dev_control`) uses its dev split, so the agent never sees the
        items it is scored on."""
        result = evaluate_sampler(
            self._sampler(sampler_path), self.tokenizer, task, split, items, self.spec.seed, CONTROL_MAX_TOKENS
        )
        return {**asdict(result), "split": "control" if split == "hidden" else f"control_{split}"}


class BudgetedEnvironment:
    """The episode's environment with the time and budget left appended to every command's output, and every secret
    value blanked out of that output.

    Agents that never call `budget` ran out of time or steps without submitting; a line in each observation keeps
    the limits in view. The blanking is the last layer against a leak: whatever a command prints (an `env`, a
    `/proc/*/environ`, an error message) passes through here before the agent, the model provider or the trajectory
    sees it. Everything else is delegated to the wrapped environment.
    """

    def __init__(self, inner, status: Callable[[], str], secrets: tuple[str, ...] = ()):
        self.inner = inner
        self.status = status
        self.secrets = secret_values(secrets)

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        output = redact_value(self.inner.execute(action, cwd, timeout=timeout), self.secrets)
        return {**output, "output": f"{output.get('output', '')}\n{self.status()}"}

    def __getattr__(self, name: str):
        return getattr(self.inner, name)


def budget_line(seconds_left: int, budget: Budget, remaining: dict) -> str:
    minutes, seconds = divmod(max(0, seconds_left), 60)
    return (
        f"[left] time {minutes} min {seconds:02d} s; optimizer steps {remaining['optim_steps']} of "
        f"{budget.optim_steps}; sampled sequences {remaining['sampled_sequences']} of {budget.sampled_sequences}; "
        f"training runs {remaining['training_runs']} of {budget.training_runs}; dev_eval calls "
        f"{remaining['dev_evals']} of {budget.dev_evals}"
    )


@dataclass(frozen=True)
class SessionConfig:
    """Everything an episode needs; the same fields are the OpenEnv `reset` arguments."""

    task: str
    tier: int | None = None
    hidden_tiers: tuple[int | None, ...] | None = None
    base_model: str = "Qwen/Qwen3-0.6B"
    seed: int = 0
    samples: int = 20
    dev_items: int = 100
    hidden_items: int = 200
    max_tokens: int = 512
    """Completion tokens per hidden and dev answer (stated in TASK.md); a cut-off answer scores 0."""
    hidden_shift: Literal["none", "kind"] = "none"
    workspace: Literal["plain", "hinted"] = "plain"
    """`kind`: hidden and dev items are worded differently from the samples (`tasks.kind_shift`)."""
    control_task: str = "ho_syllogism"
    """Base Qwen3-0.6B answers it well (0.72, format 1.00 on the Dec 4 screen), so a submission has accuracy to
    lose; rg_arithmetic_control scored 0.04 with 6% formatted answers and could never show a loss."""
    control_items: int = 100
    """Unrelated items scored before and after; 0 turns the retention penalty off."""
    control_tolerance: float = CONTROL_TOLERANCE
    control_cap: float = CONTROL_CAP
    dev_control: bool = False
    """`dev_eval` also reports the checkpoint's and the untrained model's accuracy on dev-split control items, so the
    agent can see forgetting before it submits. `run.py` turns it on (its `--dev-control` default)."""
    command_timeout: int = 600
    command_memory_mb: int | None = COMMAND_MEMORY_MB
    """Each sandboxed command's data limit (`sandbox.memory_prelude`); None or 0 for none. Not applied in local mode."""
    budget: Budget = field(default_factory=Budget)


@dataclass(frozen=True)
class Infrastructure:
    """Where the episode runs: the training server and the sandbox. Set by the operator, never by the agent."""

    tuft_url: str
    tuft_api_key: str = field(repr=False)
    sandbox_python: Path
    hf_home: Path | None = None
    sandbox: Literal["bwrap", "local", "modal"] = "bwrap"
    secrets: tuple[str, ...] = field(default=(), repr=False)
    """Values blanked out of every command's output, on top of the TuFT key: the agent model's key and anything else
    the operator holds. Never shown to the agent."""
    modal_credentials: tuple[str, str] | None = field(default=None, repr=False)
    """(MODAL_TOKEN_ID, MODAL_TOKEN_SECRET) for `sandbox="modal"`. run.py takes every secret out of its environment
    first, so Modal's client gets them from here; None lets Modal read its own config (~/.modal.toml)."""


class EpisodeSession:
    """Workspace, broker and sandbox for one episode; `finish()` scores it and releases everything."""

    def __init__(self, config: SessionConfig, infra: Infrastructure, root: Path | None = None):
        if config.task not in SCREENABLE:
            raise ValueError(f"unknown task {config.task!r}")
        if config.control_items and config.control_task not in SCREENABLE:
            raise ValueError(f"unknown control task {config.control_task!r}")
        self.config = config
        self.infra = infra
        self.root = root or Path(tempfile.mkdtemp(prefix="pbep-"))
        self.root.mkdir(parents=True, exist_ok=True)
        task = SCREENABLE[config.task]
        self.spec = EpisodeSpec(
            task_id=config.task,
            base_model=config.base_model,
            tier=config.tier,
            samples=config.samples,
            dev_items=config.dev_items,
            command_timeout=config.command_timeout,
            command_memory_mb=config.command_memory_mb if infra.sandbox != "local" else None,
            seed=config.seed,
            max_tokens=config.max_tokens,
            hidden_items=config.hidden_items,
            workspace=config.workspace,
            control_items=config.control_items,
            control_tolerance=config.control_tolerance,
            control_cap=config.control_cap,
            dev_control=config.dev_control and bool(config.control_items),
        )
        service = tinker.ServiceClient(base_url=infra.tuft_url, api_key=infra.tuft_api_key)
        hidden_tiers = config.hidden_tiers or (config.tier,)
        hidden_task = kind_shifted(task) if config.hidden_shift == "kind" else task
        self.scorer = Scorer(service, hidden_task, self.spec, hidden_tiers, config.hidden_items, config.max_tokens)
        self.workspace = build(self.root / "workspace", self.spec, task, config.budget)
        socket_dir = self.root / "sockets"
        if len(str(socket_dir / "broker.sock")) > 100:  # AF_UNIX paths stop at 104 bytes (macOS) or 108 (Linux)
            socket_dir = Path(tempfile.mkdtemp(prefix="pbsk-"))
        self._control_dev_base: float | None = None
        self.state = BrokerState(meter=Meter(config.budget), dev_eval=self._dev_eval, base_model=config.base_model)
        self._servers = Servers(socket_dir, infra.tuft_url, infra.tuft_api_key, self.state)
        self._host_bridge = None
        self._remote = None
        if infra.sandbox == "modal":
            # modal is only needed on this path: the bwrap and local paths run without it installed.
            import modal  # noqa: PLC0415

            from posttrain_broker.episode.remote import (  # noqa: PLC0415
                ModalSandboxEnvironment,
                RemoteSandbox,
                sandbox_image,
            )

            client = modal.Client.from_credentials(*infra.modal_credentials) if infra.modal_credentials else None
            app = modal.App.lookup(os.environ.get("PB_MODAL_APP", "pb-eval"), create_if_missing=True, client=client)
            self._remote = RemoteSandbox(app, sandbox_image(), self.workspace, socket_dir, client=client)
            environment = ModalSandboxEnvironment(
                remote=self._remote,
                workspace=self.workspace,
                base_model=config.base_model,
                timeout=config.command_timeout,
                memory_mb=config.command_memory_mb,
            )
        elif infra.sandbox == "local":
            self._host_bridge = HostBridge(socket_dir)
            environment = LocalBridgeEnvironment(
                workspace=self.workspace,
                python=infra.sandbox_python,
                base_model=config.base_model,
                hf_home=infra.hf_home,
                timeout=config.command_timeout,
            )
        else:
            environment = SandboxEnvironment(
                workspace=self.workspace,
                socket_dir=socket_dir,
                python=infra.sandbox_python,
                base_model=config.base_model,
                hf_home=infra.hf_home,
                timeout=config.command_timeout,
                memory_mb=config.command_memory_mb,
            )
        self.environment = BudgetedEnvironment(
            environment,
            lambda: budget_line(self.seconds_left(), config.budget, self.state.meter.status()["remaining"]),
            (infra.tuft_api_key, *infra.secrets),
        )
        self.started = time.monotonic()
        self.ended = False
        self.result: dict | None = None

    def _dev_eval(self, sampler_path: str) -> dict:
        """The dev score, plus with `dev_control` the control accuracy on dev-split items, now and untrained."""
        result = self.scorer.dev(sampler_path)
        if not self.spec.dev_control:
            return result
        control = SCREENABLE[self.config.control_task]
        if self._control_dev_base is None:
            self._control_dev_base = self.scorer.control(None, control, self.config.control_items, "dev")["accuracy"]
        current = self.scorer.control(sampler_path, control, self.config.control_items, "dev")["accuracy"]
        return {**result, "control_accuracy": current, "control_base_accuracy": self._control_dev_base}

    @property
    def task_text(self) -> str:
        return (self.workspace / "TASK.md").read_text()

    def seconds_left(self) -> int:
        return max(0, self.config.budget.wall_seconds - int(time.monotonic() - self.started))

    def run(self, command: str) -> dict[str, Any]:
        """Run one shell command in the sandbox. The submit marker on its own ends the episode."""
        if self.ended:
            return {"output": "The episode has ended.", "returncode": -1, "exception_info": "", "ended": True}
        if self.seconds_left() == 0:
            self.ended = True
            return {"output": "Time is up.", "returncode": -1, "exception_info": "", "ended": True}
        try:
            output = self.environment.execute({"command": command})
        except Submitted:
            self.ended = True
            return {"output": "Episode ended.", "returncode": 0, "exception_info": "", "ended": True}
        return {**output, "ended": False}

    def finish(self, extra: dict | None = None) -> dict:
        """Stop the services, score the last submission against the base model on the hidden split, clean up."""
        if self.result is not None:
            return self.result
        self.ended = True
        self.close_services()
        submitted = self.state.submissions[-1].sampler_path if self.state.submissions else None
        base_hidden = self.scorer.hidden(None)
        final_hidden = self.scorer.hidden(submitted) if submitted else None
        uplift = (final_hidden["accuracy"] - base_hidden["accuracy"]) if final_hidden else 0.0
        control_base = control_final = None
        penalty = 0.0
        if submitted and self.config.control_items:
            control = SCREENABLE[self.config.control_task]
            control_base = self.scorer.control(None, control, self.config.control_items)
            control_final = self.scorer.control(submitted, control, self.config.control_items)
            penalty = retention_penalty(
                control_base["accuracy"],
                control_final["accuracy"],
                self.config.control_tolerance,
                self.config.control_cap,
            )
        self.result = {
            "task": self.config.task,
            "tier": self.config.tier,
            "hidden_tiers": list(self.scorer.hidden_tiers),
            "seconds": time.monotonic() - self.started,
            "usage": self.state.meter.status(),
            "submissions": [asdict(s) for s in self.state.submissions],
            "base_hidden": base_hidden,
            "final_hidden": final_hidden,
            "uplift": uplift,
            "hidden_shift": self.config.hidden_shift,
            "workspace": self.config.workspace,
            "max_tokens": self.config.max_tokens,
            "control_base": control_base,
            "control_final": control_final,
            "retention_penalty": penalty,
            "reward": uplift - penalty,
            **(extra or {}),
        }
        return self.result

    def close_services(self) -> None:
        if getattr(self, "_remote", None) is not None:  # first: it copies the workspace back
            self._remote.close()
            self._remote = None
        if self._servers is not None:
            self._servers.close()
            self._servers = None
        if self._host_bridge is not None:
            self._host_bridge.close()
            self._host_bridge = None
