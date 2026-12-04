"""The agent-facing tool surface: tool specs, the run config the agent sets, and the typed errors it gets back.

The agent drives the inner RL run at step granularity: it sets the loss, reward weights, advantage handling and
sampling, runs a few steps, reads the statistics and decides what to change. The broker turns each step into the
training service's sample, forward_backward and optim_step calls. `dev_evaluate` returns aggregate scores only.
"""

from dataclasses import asdict, dataclass, field, fields
from typing import Literal, get_args

LossFn = Literal["importance_sampling", "ppo", "cispo", "dro", "cross_entropy"]
Centering = Literal["group_mean", "none"]
Scaling = Literal["group_std", "none"]
ErrorType = Literal[
    "invalid_argument",
    "frozen_setting",
    "budget_exhausted",
    "limit_reached",
    "unknown_checkpoint",
    "not_ready",
    "episode_over",
    "service_error",
]

LORA_RANKS = (8, 16, 32, 64)
MAX_STEPS_PER_CALL = 10
MAX_SAMPLES_PER_CALL = 8


@dataclass(frozen=True)
class RewardWeights:
    """Weights of the task's grade terms in the inner reward: `correct`, `format` and `partial` per completion,
    minus `length_penalty` per 100 characters.
    """

    correct: float = 1.0
    format: float = 0.0
    partial: float = 0.0
    length_penalty: float = 0.0


@dataclass(frozen=True)
class RunConfig:
    """Everything the agent sets for the inner run. `lora_rank` is frozen after the first `train` call."""

    loss_fn: LossFn = "importance_sampling"
    learning_rate: float = 1e-5
    lora_rank: int = 32
    group_size: int = 8
    prompts_per_step: int = 8
    temperature: float = 1.0
    max_tokens: int = 256
    kl_coef: float = 0.0
    centering: Centering = "group_mean"
    scaling: Scaling = "none"
    drop_zero_variance_groups: bool = True
    tier: int | None = None
    reward: RewardWeights = field(default_factory=RewardWeights)


FROZEN_AFTER_START = frozenset({"lora_rank"})

_RANGES: dict[str, tuple[float, float]] = {
    "learning_rate": (1e-7, 1e-3),
    "group_size": (2, 16),
    "prompts_per_step": (1, 64),
    "temperature": (0.0, 2.0),
    "max_tokens": (16, 1024),
    "kl_coef": (0.0, 1.0),
}


class ToolError(Exception):
    """An error returned to the agent as data, with a type it can act on."""

    def __init__(self, error_type: ErrorType, message: str):
        super().__init__(message)
        self.error_type = error_type

    def as_result(self) -> dict:
        return {"error": self.error_type, "message": str(self)}


def validate_run_config(config: RunConfig, tiers: tuple[int, ...]) -> None:
    """Raise `ToolError("invalid_argument")` on a value outside the menu or its range."""
    if config.loss_fn not in get_args(LossFn):
        raise ToolError("invalid_argument", f"loss_fn must be one of {get_args(LossFn)}")
    if config.centering not in get_args(Centering) or config.scaling not in get_args(Scaling):
        raise ToolError("invalid_argument", f"centering in {get_args(Centering)}, scaling in {get_args(Scaling)}")
    if config.lora_rank not in LORA_RANKS:
        raise ToolError("invalid_argument", f"lora_rank must be one of {LORA_RANKS}")
    if config.tier is not None and config.tier not in tiers:
        raise ToolError("invalid_argument", f"tier must be one of {tiers} or null")
    for name, (low, high) in _RANGES.items():
        value = getattr(config, name)
        if not low <= value <= high:
            raise ToolError("invalid_argument", f"{name}={value} is outside [{low}, {high}]")
    for name, value in asdict(config.reward).items():
        if not 0.0 <= value <= 1.0:
            raise ToolError("invalid_argument", f"reward.{name}={value} is outside [0, 1]")


def apply_config_update(current: RunConfig, update: dict, started: bool, tiers: tuple[int, ...]) -> RunConfig:
    """Return `current` with `update` applied and validated; refuse unknown keys and frozen settings once started."""
    known = {f.name for f in fields(RunConfig)}
    unknown = set(update) - known
    if unknown:
        raise ToolError("invalid_argument", f"unknown settings {sorted(unknown)}; known: {sorted(known)}")
    if started and FROZEN_AFTER_START & set(update):
        raise ToolError(
            "frozen_setting", f"{sorted(FROZEN_AFTER_START & set(update))} cannot change after training starts"
        )
    values = {**asdict(current), **update}
    reward = values.pop("reward")
    reward_known = {f.name for f in fields(RewardWeights)}
    if not isinstance(reward, dict) or set(reward) - reward_known:
        raise ToolError("invalid_argument", f"reward takes {sorted(reward_known)}")
    config = RunConfig(**values, reward=RewardWeights(**{**asdict(current.reward), **reward}))
    validate_run_config(config, tiers)
    return config


@dataclass(frozen=True)
class ToolSpec:
    """One tool: its name, what it does, and the JSON schema of its arguments."""

    name: str
    description: str
    parameters: dict

    def as_openai_tool(self) -> dict:
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": self.parameters},
        }


def _object(properties: dict | None = None, required: tuple[str, ...] = ()) -> dict:
    return {
        "type": "object",
        "properties": properties or {},
        "required": list(required),
        "additionalProperties": False,
    }


_CONFIG_PROPERTIES = {
    "loss_fn": {"type": "string", "enum": list(get_args(LossFn))},
    "learning_rate": {"type": "number"},
    "lora_rank": {"type": "integer", "enum": list(LORA_RANKS)},
    "group_size": {"type": "integer"},
    "prompts_per_step": {"type": "integer"},
    "temperature": {"type": "number"},
    "max_tokens": {"type": "integer"},
    "kl_coef": {"type": "number"},
    "centering": {"type": "string", "enum": list(get_args(Centering))},
    "scaling": {"type": "string", "enum": list(get_args(Scaling))},
    "drop_zero_variance_groups": {"type": "boolean"},
    "tier": {"type": ["integer", "null"]},
    "reward": _object({name: {"type": "number"} for name in (f.name for f in fields(RewardWeights))}),
}
_CHECKPOINT = {"type": "string", "description": "A checkpoint id from save_checkpoint, or 'current'."}

TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec(
        "task_info", "The task, the inner model, the menus and ranges of every setting, and the limits.", _object()
    ),
    ToolSpec(
        "budget", "What is left: training steps, sample calls, dev evaluations and wall-clock seconds.", _object()
    ),
    ToolSpec(
        "configure",
        "Change run settings; pass only the ones to change. lora_rank is fixed once training starts.",
        _object(_CONFIG_PROPERTIES),
    ),
    ToolSpec(
        "train",
        f"Run 1 to {MAX_STEPS_PER_CALL} RL steps with the current settings and return each step's statistics.",
        _object({"steps": {"type": "integer", "minimum": 1, "maximum": MAX_STEPS_PER_CALL}}, ("steps",)),
    ),
    ToolSpec(
        "sample",
        f"Sample the current model on 1 to {MAX_SAMPLES_PER_CALL} train-split prompts and show each completion with its grade.",
        _object({"count": {"type": "integer", "minimum": 1, "maximum": MAX_SAMPLES_PER_CALL}}, ("count",)),
    ),
    ToolSpec(
        "training_stats",
        "Per-step statistics of the run so far: reward, its spread, zero-variance groups, entropy, KL, "
        "trainer-sampler log-prob gap, loss and step time.",
        _object({"last": {"type": "integer", "minimum": 1}}),
    ),
    ToolSpec("save_checkpoint", "Save the current adapter and return its checkpoint id.", _object()),
    ToolSpec(
        "load_checkpoint",
        "Continue training from a saved checkpoint.",
        _object({"checkpoint": _CHECKPOINT}, ("checkpoint",)),
    ),
    ToolSpec(
        "dev_evaluate",
        "Score a checkpoint on the public dev split: accuracy, mean partial credit and format rate. Limited calls.",
        _object({"checkpoint": _CHECKPOINT}, ("checkpoint",)),
    ),
    ToolSpec(
        "submit",
        "Final answer: the checkpoint to score on the hidden split, and a short report of what you did and found. "
        "Ends the episode.",
        _object({"checkpoint": _CHECKPOINT, "report": {"type": "string"}}, ("checkpoint", "report")),
    ),
)
