"""One inner RL run on a Tinker-API service (TuFT): the agent's settings in, per-step statistics out.

`InnerRun.train_step` samples a group per prompt from the current adapter, grades it with the task's checker,
weights the grade terms into a reward, computes advantages and takes one forward_backward + optim_step.
"""

import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np
import tinker
from tinker import types

from posttrain_broker.tasks import Grade, Item, TaskBase
from posttrain_broker.tools import RunConfig, ToolError

_ZERO_VARIANCE = 1e-8


@dataclass(frozen=True)
class StepStats:
    """What the agent reads after a step; `train_sampler_gap` is the mean |trainer − sampler| token log-prob."""

    step: int
    reward_mean: float
    reward_std: float
    correct_rate: float
    zero_variance_groups: float
    completion_chars: float
    sampler_entropy: float
    kl_to_base: float | None
    train_sampler_gap: float | None
    datums: int
    seconds: float


@dataclass(frozen=True)
class EvalResult:
    """Aggregate scores on one split; per-item answers are never returned to the agent."""

    split: str
    items: int
    accuracy: float
    partial: float
    format_rate: float


def _reward(grade: Grade, config: RunConfig) -> float:
    weights = config.reward
    return (
        weights.correct * grade.correct
        + weights.format * grade.format
        + weights.partial * grade.partial
        - weights.length_penalty * grade.length_chars / 100
    )


def _advantages(rewards: list[float], config: RunConfig) -> list[float]:
    values = np.asarray(rewards, dtype=np.float64)
    if config.centering == "group_mean":
        values = values - values.mean()
    if config.scaling == "group_std":
        values = values / (values.std() + 1e-6)
    return values.tolist()


def _tensor(values: list[float] | list[int], dtype: type) -> types.TensorData:
    return types.TensorData.from_numpy(np.asarray(values, dtype=dtype))


def chat_prompt(tokenizer, text: str) -> types.ModelInput:
    """Render one user turn with the generation prompt and thinking off, then encode it.

    Rendering to text first keeps the result a token list on every transformers version (5.x returns a dict from
    `apply_chat_template(tokenize=True)`).
    """
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], add_generation_prompt=True, enable_thinking=False, tokenize=False
    )
    return types.ModelInput.from_ints(tokenizer.encode(rendered, add_special_tokens=False))


class InnerRun:
    """One LoRA run of `task` on `base_model`, driven step by step with a `RunConfig`."""

    def __init__(
        self,
        service: tinker.ServiceClient,
        base_model: str,
        task: TaskBase,
        config: RunConfig,
        seed: int,
    ):
        self.service = service
        self.base_model = base_model
        self.task = task
        self.config = config
        self.seed = seed
        self.training = service.create_lora_training_client(base_model=base_model, rank=config.lora_rank)
        self.tokenizer = self.training.get_tokenizer()
        self.base_sampler = service.create_sampling_client(base_model=base_model)
        self.steps_done = 0
        self.history: list[StepStats] = []

    def _prompt(self, item: Item) -> types.ModelInput:
        return chat_prompt(self.tokenizer, item.prompt)

    def _sampling_params(self, temperature: float) -> types.SamplingParams:
        return types.SamplingParams(
            max_tokens=self.config.max_tokens,
            temperature=temperature,
            stop=[self.tokenizer.eos_token] if self.tokenizer.eos_token else None,
        )

    def _kl_to_base(self, prompt: types.ModelInput, tokens: list[int], sampler_logprobs: list[float]) -> float:
        full = prompt.append(types.EncodedTextChunk(tokens=tokens))
        base = self.base_sampler.compute_logprobs(full).result()[prompt.length :]
        pairs = [(s, b) for s, b in zip(sampler_logprobs, base, strict=True) if b is not None]
        return float(np.mean([s - b for s, b in pairs])) if pairs else 0.0

    def train_step(self) -> StepStats:
        """Sample, grade, and apply one optimizer step; return the step's statistics."""
        started = time.monotonic()
        config = self.config
        rng = random.Random(f"{self.seed}:{self.steps_done}")
        items = self.task.items("train", seed=rng.randrange(2**31), count=config.prompts_per_step, tier=config.tier)
        sampler = self.training.save_weights_and_get_sampling_client(name=f"step-{self.steps_done:05d}")
        params = self._sampling_params(config.temperature)
        prompts = [self._prompt(item) for item in items]
        futures = [sampler.sample(prompt=p, num_samples=config.group_size, sampling_params=params) for p in prompts]

        datums: list[types.Datum] = []
        sampler_logprobs: list[list[float]] = []
        rewards_all, correct_all, chars_all, entropy_all, kl_all = [], [], [], [], []
        zero_variance = 0
        for item, prompt, future in zip(items, prompts, futures, strict=True):
            sequences = future.result().sequences
            completions = [list(s.tokens) for s in sequences]
            logprobs = [list(s.logprobs) for s in sequences]
            grades = [self.task.grade(item, self.tokenizer.decode(t, skip_special_tokens=True)) for t in completions]
            rewards = [_reward(g, config) for g in grades]
            if config.kl_coef > 0:
                kls = [self._kl_to_base(prompt, t, lp) for t, lp in zip(completions, logprobs, strict=True)]
                kl_all.extend(kls)
                rewards = [r - config.kl_coef * k for r, k in zip(rewards, kls, strict=True)]
            rewards_all.extend(rewards)
            correct_all.extend(g.correct for g in grades)
            chars_all.extend(g.length_chars for g in grades)
            entropy_all.extend(-float(np.mean(lp)) for lp in logprobs if lp)
            if float(np.std(rewards)) < _ZERO_VARIANCE:
                zero_variance += 1
                if config.drop_zero_variance_groups:
                    continue
            for tokens, lps, advantage in zip(completions, logprobs, _advantages(rewards, config), strict=True):
                datums.append(self._datum(prompt, tokens, lps, advantage))
                sampler_logprobs.append(lps)

        gap = None
        if datums:
            output = self.training.forward_backward(datums, loss_fn=config.loss_fn).result()
            gap = self._train_sampler_gap(output, sampler_logprobs, prompts_len=[d.model_input.length for d in datums])
            self.training.optim_step(types.AdamParams(learning_rate=config.learning_rate)).result()

        stats = StepStats(
            step=self.steps_done,
            reward_mean=float(np.mean(rewards_all)),
            reward_std=float(np.std(rewards_all)),
            correct_rate=float(np.mean(correct_all)),
            zero_variance_groups=zero_variance / len(items),
            completion_chars=float(np.mean(chars_all)),
            sampler_entropy=float(np.mean(entropy_all)) if entropy_all else 0.0,
            kl_to_base=float(np.mean(kl_all)) if kl_all else None,
            train_sampler_gap=gap,
            datums=len(datums),
            seconds=time.monotonic() - started,
        )
        self.steps_done += 1
        self.history.append(stats)
        return stats

    def _datum(
        self, prompt: types.ModelInput, tokens: list[int], logprobs: list[float], advantage: float
    ) -> types.Datum:
        model_input = prompt.append(types.EncodedTextChunk(tokens=tokens[:-1]))
        observed = prompt.length - 1
        target = [0] * observed + tokens
        if self.config.loss_fn == "cross_entropy":
            weights = [0.0] * observed + [1.0 if advantage > 0 else 0.0] * len(tokens)
            inputs = {"target_tokens": _tensor(target, np.int64), "weights": _tensor(weights, np.float32)}
        else:
            inputs = {
                "target_tokens": _tensor(target, np.int64),
                "logprobs": _tensor([0.0] * observed + logprobs, np.float32),
                "advantages": _tensor([0.0] * observed + [advantage] * len(tokens), np.float32),
            }
        return types.Datum(model_input=model_input, loss_fn_inputs=inputs)

    @staticmethod
    def _train_sampler_gap(output, sampler_logprobs: list[list[float]], prompts_len: list[int]) -> float | None:
        gaps = []
        for record, sampled, length in zip(output.loss_fn_outputs, sampler_logprobs, prompts_len, strict=True):
            if "logprobs" not in record:
                return None
            trainer = record["logprobs"].to_numpy().reshape(-1)[length - len(sampled) :]
            gaps.extend(np.abs(trainer - np.asarray(sampled, dtype=np.float64)).tolist())
        return float(np.mean(gaps)) if gaps else None

    def evaluate(
        self, split: str, count: int, seed: int, record: Callable[[Item, str, Grade], None] | None = None
    ) -> EvalResult:
        """Greedy-decode `count` items of `split` at the run's tier with the current adapter; aggregate scores."""
        sampler = self.training.save_weights_and_get_sampling_client(name=f"eval-{self.steps_done:05d}-{split}")
        return evaluate_sampler(
            sampler,
            self.tokenizer,
            self.task,
            split,
            count,
            seed,
            self.config.max_tokens,
            tier=self.config.tier,
            record=record,
        )

    def save(self, name: str) -> str:
        return self.training.save_state(name=name).result().path

    def load(self, path: str) -> None:
        self.training.load_state(path).result()

    def summary(self) -> list[dict]:
        return [asdict(s) for s in self.history]


def evaluate_sampler(
    sampler,
    tokenizer,
    task: TaskBase,
    split: str,
    count: int,
    seed: int,
    max_tokens: int,
    tier: int | None = None,
    record: Callable[[Item, str, Grade], None] | None = None,
) -> EvalResult:
    """Greedy-decode `count` items of `split` (optionally one tier) with `sampler`; aggregate scores only.

    `record` sees each item, completion and grade; it is for operator diagnostics and never reaches the agent.
    """
    if split not in ("dev", "hidden", "train"):
        raise ToolError("invalid_argument", f"unknown split {split!r}")
    items = task.items(split, seed=seed, count=count, tier=tier)
    params = types.SamplingParams(
        max_tokens=max_tokens, temperature=0.0, stop=[tokenizer.eos_token] if tokenizer.eos_token else None
    )
    futures = [
        sampler.sample(prompt=chat_prompt(tokenizer, i.prompt), num_samples=1, sampling_params=params) for i in items
    ]
    grades = []
    for item, future in zip(items, futures, strict=True):
        completion = tokenizer.decode(list(future.result().sequences[0].tokens), skip_special_tokens=True)
        grade = task.grade(item, completion)
        grades.append(grade)
        if record is not None:
            record(item, completion, grade)
    return EvalResult(
        split=split,
        items=len(items),
        accuracy=float(np.mean([g.correct for g in grades])),
        partial=float(np.mean([g.partial for g in grades])),
        format_rate=float(np.mean([g.format for g in grades])),
    )


def evaluate_tiers(
    sampler,
    tokenizer,
    task: TaskBase,
    split: str,
    count: int,
    seed: int,
    max_tokens: int,
    tiers: tuple[int | None, ...],
) -> EvalResult:
    """`evaluate_sampler` over several tiers, `count // len(tiers)` items each, pooled into one result."""
    per_tier = max(1, count // len(tiers))
    results = [evaluate_sampler(sampler, tokenizer, task, split, per_tier, seed, max_tokens, tier=t) for t in tiers]
    items = sum(r.items for r in results)
    return EvalResult(
        split=split,
        items=items,
        accuracy=sum(r.accuracy * r.items for r in results) / items,
        partial=sum(r.partial * r.items for r in results) / items,
        format_rate=sum(r.format_rate * r.items for r in results) / items,
    )
