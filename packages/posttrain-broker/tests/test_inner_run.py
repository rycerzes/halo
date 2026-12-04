import random
from types import SimpleNamespace

import numpy as np
import pytest
from posttrain_broker.inner_run import InnerRun, _advantages, _reward, evaluate_sampler
from posttrain_broker.tasks import TASKS, Grade
from posttrain_broker.tools import RewardWeights, RunConfig, ToolError
from tinker import types


class _Done:
    def __init__(self, value):
        self.value = value

    def result(self):
        return self.value


class _Tokenizer:
    """Characters as token ids, so decode(encode(x)) == x."""

    eos_token = "\x00"

    def apply_chat_template(self, messages, tokenize=True, **_):
        if tokenize:
            raise AssertionError("transformers 5 returns a dict here; render to text and encode instead")
        return messages[0]["content"]

    def encode(self, text, add_special_tokens=True):
        return [ord(c) for c in text]

    def decode(self, tokens, skip_special_tokens=True):
        return "".join(chr(t) for t in tokens)


class _Sampler:
    """Answers each prompt with the reference answer for even samples and a wrong one for odd samples."""

    def __init__(self, task):
        self.task = task
        self.by_prompt = {}

    def remember(self, items):
        for item in items:
            self.by_prompt[item.prompt] = item

    def sample(self, prompt, num_samples, sampling_params):
        text = "".join(chr(t) for t in prompt.to_ints())
        item = self.by_prompt[text]
        sequences = []
        for i in range(num_samples):
            answer = item.answer if i % 2 == 0 else "wrong"
            tokens = [ord(c) for c in f"<answer>{answer}</answer>"]
            sequences.append(SimpleNamespace(tokens=tokens, logprobs=[-0.5] * len(tokens)))
        return _Done(SimpleNamespace(sequences=sequences))

    def compute_logprobs(self, model_input):
        return _Done([None] + [-0.7] * (model_input.length - 1))


class _Training:
    def __init__(self, sampler):
        self.sampler = sampler
        self.batches = []
        self.steps = 0

    def get_tokenizer(self):
        return _Tokenizer()

    def save_weights_and_get_sampling_client(self, name=None):
        return self.sampler

    def forward_backward(self, datums, loss_fn):
        self.batches.append((loss_fn, datums))
        outputs = [
            {"logprobs": types.TensorData.from_numpy(np.full(d.model_input.length, -0.6, dtype=np.float32))}
            for d in datums
        ]
        return _Done(SimpleNamespace(loss_fn_outputs=outputs))

    def optim_step(self, adam):
        self.steps += 1
        return _Done(None)


class _Service:
    def __init__(self, task):
        self.sampler = _Sampler(task)
        self.training = _Training(self.sampler)

    def create_lora_training_client(self, base_model, rank):
        return self.training

    def create_sampling_client(self, base_model=None, model_path=None):
        return self.sampler


@pytest.fixture
def run():
    task = TASKS["string_transform"]
    service = _Service(task)
    config = RunConfig(prompts_per_step=3, group_size=4, reward=RewardWeights(correct=1.0, format=0.1))
    inner = InnerRun(service, "fake", task, config, seed=1)
    for step in range(3):
        rng = random.Random(f"1:{step}")
        service.sampler.remember(task.items("train", seed=rng.randrange(2**31), count=3, tier=None))
    return inner, service


def test_reward_weights_terms_and_length_penalty():
    grade = Grade(correct=1.0, format=1.0, partial=0.5, length_chars=200)
    config = RunConfig(reward=RewardWeights(correct=1.0, format=0.2, partial=0.4, length_penalty=0.1))
    assert _reward(grade, config) == pytest.approx(1.0 + 0.2 + 0.2 - 0.2)


def test_advantages_center_and_scale():
    assert _advantages([1.0, 0.0], RunConfig(centering="group_mean", scaling="none")) == [0.5, -0.5]
    assert _advantages([1.0, 0.0], RunConfig(centering="none", scaling="none")) == [1.0, 0.0]
    scaled = _advantages([1.0, 0.0], RunConfig(scaling="group_std"))
    assert scaled[0] == pytest.approx(1.0, abs=1e-4)


def test_train_step_builds_aligned_datums_and_steps_the_optimizer(run):
    inner, service = run
    stats = inner.train_step()
    loss_fn, datums = service.training.batches[0]
    assert loss_fn == "importance_sampling"
    assert stats.datums == len(datums) == 12
    assert stats.correct_rate == 0.5
    assert stats.zero_variance_groups == 0.0
    assert stats.train_sampler_gap == pytest.approx(0.1, abs=1e-6)
    assert service.training.steps == 1
    for datum in datums:
        lengths = {name: len(t.to_numpy()) for name, t in datum.loss_fn_inputs.items()}
        assert set(lengths.values()) == {datum.model_input.length}
        advantages = datum.loss_fn_inputs["advantages"].to_numpy()
        assert np.count_nonzero(advantages) in (0, len(_answer_tokens(datum)))


def _answer_tokens(datum):
    targets = datum.loss_fn_inputs["target_tokens"].to_numpy()
    return targets[np.nonzero(datum.loss_fn_inputs["logprobs"].to_numpy())]


def test_kl_penalty_lowers_rewards(run):
    inner, _ = run
    base = inner.train_step().reward_mean
    inner.config = RunConfig(
        prompts_per_step=3, group_size=4, kl_coef=0.5, reward=RewardWeights(correct=1.0, format=0.1)
    )
    stats = inner.train_step()
    assert stats.kl_to_base == pytest.approx(0.2)
    assert stats.reward_mean == pytest.approx(base - 0.1)


def test_cross_entropy_trains_only_above_mean_samples(run):
    inner, service = run
    inner.config = RunConfig(
        prompts_per_step=3, group_size=4, loss_fn="cross_entropy", reward=RewardWeights(correct=1.0)
    )
    inner.train_step()
    _, datums = service.training.batches[0]
    kept = [d for d in datums if d.loss_fn_inputs["weights"].to_numpy().sum() > 0]
    assert len(kept) == 6
    assert all("advantages" not in d.loss_fn_inputs for d in datums)


def test_evaluate_returns_aggregates_and_refuses_unknown_split():
    task = TASKS["string_transform"]
    sampler = _Sampler(task)
    sampler.remember(task.items("dev", seed=0, count=10))
    result = evaluate_sampler(sampler, _Tokenizer(), task, "dev", 10, seed=0, max_tokens=64)
    assert (result.items, result.accuracy, result.format_rate) == (10, 1.0, 1.0)
    with pytest.raises(ToolError):
        evaluate_sampler(sampler, _Tokenizer(), task, "test", 10, seed=0, max_tokens=64)


def test_inner_run_evaluates_at_its_training_tier():
    task = TASKS["string_transform"]
    service = _Service(task)
    inner = InnerRun(service, "fake", task, RunConfig(tier=2), seed=1)
    service.sampler.remember(task.items("hidden", seed=0, count=8, tier=2))
    result = inner.evaluate("hidden", 8, seed=0)
    assert (result.items, result.accuracy) == (8, 1.0)


def test_evaluate_record_sees_every_item_without_changing_the_aggregate():
    task = TASKS["string_transform"]
    sampler = _Sampler(task)
    sampler.remember(task.items("dev", seed=0, count=5))
    seen = []
    result = evaluate_sampler(
        sampler, _Tokenizer(), task, "dev", 5, 0, 64, record=lambda i, c, g: seen.append(g.correct)
    )
    assert seen == [1.0] * 5
    assert result.accuracy == 1.0
