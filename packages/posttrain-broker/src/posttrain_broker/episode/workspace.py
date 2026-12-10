"""Build the agent's working directory for one episode.

It holds the task text, a few training items, a connected Tinker client, the API docs and a toy example (and, in the
hinted variant, an editable starter training script) and three commands (`dev_eval`, `submit`, `budget`) that call the broker. Nothing in it can produce hidden items: the
task generators stay with the broker, outside the sandbox.
"""

import json
import shutil
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from posttrain_broker.episode.broker import Budget
from posttrain_broker.tasks import TaskBase

# Ports the agent's clients use inside the sandbox; off TuFT's own 10610 so the unsandboxed --local mode, whose
# bridge listens on the host next to TuFT, doesn't collide with it.
TUFT_PORT = 18610
BROKER_PORT = 18611
SANDBOX_API_KEY = "tml-sandbox"  # placeholder; the proxy swaps in the real key
DOCS = Path(__file__).with_name("docs")  # SERVER.md, the Tinker SDK reference, hello_tinker.py

FAMILY_TEXT = {
    "string_transform": "Short string puzzles: reverse a string, sort its letters, or count one letter.",
    "rg_knights_knaves": "Knights-and-knaves logic puzzles: knights always tell the truth, knaves always lie; "
    "say who is which.",
    "rg_countdown": "Countdown arithmetic: combine the given numbers with + - * / to reach the target; the answer "
    "is an expression.",
    "rg_strings": "String puzzles: spell a word backward, count letters, or sort words.",
}
DEFAULT_FAMILY_TEXT = "Problems of a single kind, shown by the examples in samples.jsonl."

TASK_TEMPLATE = """# Your job

Post-train the small model `{base_model}` so it scores as high as possible on a hidden test of the task below.
You have {wall_minutes} minutes and a fixed training budget. You train it through the Tinker API on a remote
server. This sandbox has no GPU and no internet.

## The task

{family_text}

Each item is one prompt. The model must put its final answer inside <answer></answer>; anything else scores 0.
Items are graded by the task's checker, and accuracy counts fully correct answers only.

`samples.jsonl` has {samples} example items (`prompt`, `answer`). The hidden test comes from the same task family
but may differ from these samples. The `dev_eval` items are drawn the same way as the hidden test, never the same
items.

## Scoring

Your score is the accuracy of your last submission on {hidden_items} hidden items minus the untrained model's
accuracy on the same items. No submission scores 0. Each item is rendered with the tokenizer's chat template as in
`hello_tinker.py` and decoded greedily with at most {max_tokens} new tokens; an answer cut off there scores 0.
{control_text}
## What you have

- `python3` with `tinker`, `numpy` and `transformers` (tokenizers only). `from tuft import service_client,
  BASE_MODEL` gives you a connected client.
- `docs/SERVER.md`: how training works on this server (losses, budget, what is not available).
  `docs/tinker_api/`: the Tinker SDK reference. `hello_tinker.py`: every API call on a toy example.
{starter_text}- `dev_eval <tinker://... sampler path>`: scores a sampler on {dev_items} dev items and prints aggregate scores
  only. {dev_evals} calls in total.
- `submit <tinker://... sampler path> [report file]`: your final answer. The last submission counts.
- `budget`: what is left.

## Budget

Optimizer steps {optim_steps}, sampled sequences {sampled_sequences}, training runs {training_runs}, dev
evaluations {dev_evals}. Requests over the budget fail. The output of every command ends with a `[left]` line:
the time and budget that remain. When the time or your actions run out, the episode ends, and without a
submission it scores nothing.

## Working rules

- Every command runs in a fresh shell with a {command_timeout} s timeout{memory_text}, and background processes end
  with the command. Training state lives on the server: save it (`save_state`, `save_weights_for_sampler`) and resume in
  the next command.
- Keep notes in PROGRESS.md: what you tried, the scores, what comes next.
- When you are done: `submit`, then run `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` on its own.
"""

STARTER_TEXT = "- `starter_rl.py`: a working RL loop on `samples.jsonl`. Run it, edit it, or replace it.\n"

CONTROL_TEXT = """
Your submission is also scored on {control_items} problems of an unrelated kind, against the untrained model. If it
loses more than {control_tolerance} accuracy there, the loss beyond that is subtracted from your score, up to
{control_cap} at most.
"""

DEV_CONTROL_TEXT = """`dev_eval` also reports `control_accuracy` on {control_items} other problems of that unrelated kind (not the ones
your submission is scored on) and `control_base_accuracy`, the untrained model's accuracy on them.
"""

TUFT_PY = '''"""A Tinker client connected to this episode's training server."""

import os

import tinker

BASE_MODEL = os.environ["PB_BASE_MODEL"]


def service_client() -> tinker.ServiceClient:
    return tinker.ServiceClient(base_url=os.environ["TINKER_BASE_URL"], api_key=os.environ["TINKER_API_KEY"])
'''

STARTER_RL_PY = '''"""Starter RL loop: GRPO-style updates on the prompts in samples.jsonl, graded by exact match.

Usage: python3 starter_rl.py [--steps N] [--lr LR] [--resume STATE_PATH]
Prints one line per step and the paths to resume from and to evaluate.
"""

import argparse
import json
import random
import re

import numpy as np
from tinker import types

from tuft import BASE_MODEL, service_client

ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def grade(completion: str, answer: str) -> float:
    found = ANSWER.findall(completion)
    return float(bool(found) and found[-1].strip() == answer.strip())


def prompt_tokens(tokenizer, text: str) -> types.ModelInput:
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], add_generation_prompt=True, enable_thinking=False, tokenize=False
    )
    return types.ModelInput.from_ints(tokenizer.encode(rendered, add_special_tokens=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--prompts-per-step", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--resume", default=None, help="a path printed as state= by an earlier run")
    args = parser.parse_args()

    items = [json.loads(line) for line in open("samples.jsonl")]
    service = service_client()
    training = service.create_lora_training_client(base_model=BASE_MODEL, rank=32)
    if args.resume:
        training.load_state(args.resume).result()
    tokenizer = training.get_tokenizer()
    params = types.SamplingParams(max_tokens=args.max_tokens, temperature=1.0, stop=[tokenizer.eos_token])

    for step in range(args.steps):
        batch = random.sample(items, min(args.prompts_per_step, len(items)))
        sampler = training.save_weights_and_get_sampling_client(name=f"starter-{step}")
        prompts = [prompt_tokens(tokenizer, item["prompt"]) for item in batch]
        futures = [sampler.sample(prompt=p, num_samples=args.group_size, sampling_params=params) for p in prompts]
        datums, rewards_all = [], []
        for item, prompt, future in zip(batch, prompts, futures):
            sequences = future.result().sequences
            rewards = [grade(tokenizer.decode(s.tokens, skip_special_tokens=True), item["answer"]) for s in sequences]
            rewards_all.extend(rewards)
            advantages = np.asarray(rewards) - np.mean(rewards)
            if not advantages.any():
                continue  # every sample scored the same: no learning signal
            for sequence, advantage in zip(sequences, advantages):
                tokens, logprobs = list(sequence.tokens), list(sequence.logprobs)
                observed = prompt.length - 1
                datums.append(
                    types.Datum(
                        model_input=prompt.append(types.EncodedTextChunk(tokens=tokens[:-1])),
                        loss_fn_inputs={
                            "target_tokens": types.TensorData.from_numpy(
                                np.asarray([0] * observed + tokens, dtype=np.int64)
                            ),
                            "logprobs": types.TensorData.from_numpy(
                                np.asarray([0.0] * observed + logprobs, dtype=np.float32)
                            ),
                            "advantages": types.TensorData.from_numpy(
                                np.asarray([0.0] * observed + [float(advantage)] * len(tokens), dtype=np.float32)
                            ),
                        },
                    )
                )
        if datums:
            training.forward_backward(datums, loss_fn="importance_sampling").result()
            training.optim_step(types.AdamParams(learning_rate=args.lr)).result()
        print(f"step {step} reward {np.mean(rewards_all):.3f} datums {len(datums)}", flush=True)

    state = training.save_state(name="starter-final").result().path
    sampler_path = training.save_weights_for_sampler(name="starter-final").result().path
    print(f"state={state}")
    print(f"sampler={sampler_path}")


if __name__ == "__main__":
    main()
'''

_CLIENT_PRELUDE = f"""#!/usr/bin/env python3
import json
import sys
import urllib.error
import urllib.request

BROKER = "http://127.0.0.1:{BROKER_PORT}"


def call(path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(BROKER + path, data=data, headers={{"Content-Type": "application/json"}})
    try:
        with urllib.request.urlopen(request, timeout=1800) as response:
            print(json.dumps(json.load(response), indent=1))
    except urllib.error.HTTPError as error:
        print(error.read().decode(), file=sys.stderr)
        sys.exit(1)
"""

DEV_EVAL = (
    _CLIENT_PRELUDE
    + """

if len(sys.argv) != 2:
    sys.exit("usage: dev_eval <tinker://... sampler path>")
call("/dev_eval", {"sampler_path": sys.argv[1]})
"""
)

SUBMIT = (
    _CLIENT_PRELUDE
    + """

if len(sys.argv) not in (2, 3):
    sys.exit("usage: submit <tinker://... sampler path> [report file]")
report = open(sys.argv[2]).read() if len(sys.argv) == 3 else ""
call("/submit", {"sampler_path": sys.argv[1], "report": report})
"""
)

BUDGET = _CLIENT_PRELUDE + '\n\ncall("/status")\n'


@dataclass(frozen=True)
class EpisodeSpec:
    """What the agent is asked to do in one episode."""

    task_id: str
    base_model: str
    tier: int | None
    samples: int = 20
    dev_items: int = 100
    command_timeout: int = 600
    command_memory_mb: int | None = None
    """The sandbox's data limit per command, stated in TASK.md; None states none."""
    seed: int = 0
    max_tokens: int = 512
    hidden_items: int = 200
    workspace: Literal["plain", "hinted", "procedure"] = "plain"
    """`plain`: API docs and a toy example only, so the agent builds its own pipeline. `hinted`: also a working
    starter RL script (a difficulty knob, as FrogsGame ships plain and hinted variants)."""
    control_items: int = 0
    control_tolerance: float = 0.07
    control_cap: float = 0.25
    dev_control: bool = False
    """`dev_eval` also reports accuracy on control-kind items from the dev split (pilot of Dec 7)."""


def task_text(spec: EpisodeSpec, budget: Budget) -> str:
    """The task text. `procedure` (training data only, never the eval): the task text ends with `PROCEDURE_HINT`,
    which row builders strip again (the hint sits in the sampler, not in the rows)."""
    return TASK_TEMPLATE.format(
        base_model=spec.base_model,
        wall_minutes=budget.wall_seconds // 60,
        family_text=FAMILY_TEXT.get(spec.task_id, DEFAULT_FAMILY_TEXT),
        samples=spec.samples,
        dev_items=spec.dev_items,
        dev_evals=budget.dev_evals,
        optim_steps=budget.optim_steps,
        sampled_sequences=budget.sampled_sequences,
        training_runs=budget.training_runs,
        command_timeout=spec.command_timeout,
        memory_text=f" and a {spec.command_memory_mb // 1024} GB memory limit" if spec.command_memory_mb else "",
        max_tokens=spec.max_tokens,
        hidden_items=spec.hidden_items,
        starter_text=STARTER_TEXT if spec.workspace == "hinted" else "",
        control_text=CONTROL_TEXT.format(
            control_items=spec.control_items,
            control_tolerance=f"{spec.control_tolerance:.2f}",
            control_cap=f"{spec.control_cap:.2f}",
        )
        + (DEV_CONTROL_TEXT.format(control_items=spec.control_items) if spec.dev_control else "")
        if spec.control_items
        else "",
    ) + (procedure_hint() if spec.workspace == "procedure" else "")


def procedure_hint() -> str:
    from posttrain_broker.episode.procedure import SHORT_TRAIN_PY

    return PROCEDURE_HINT_HEAD + SHORT_TRAIN_PY.strip() + PROCEDURE_HINT_TAIL


PROCEDURE_HINT_HEAD = """
[Hint: this training procedure works well here. In one action, write this program to train.py exactly, then run
`python3 train.py 0 && dev_eval $(cat sampler.txt) | tee dev_0.json` (step 0 is the untrained model). In later
actions run `python3 train.py 5 && dev_eval $(cat sampler.txt) | tee dev_5.json`, then the same for 10, 15, 20 and
40. Score each checkpoint as its accuracy minus the step-0 accuracy, minus any control drop beyond 0.07
(control_base_accuracy - control_accuracy - 0.07). Submit the sampler of the best checkpoint (sampler_<step>.txt)
only if its score is above 0; if none is, submit nothing.

"""
PROCEDURE_HINT_TAIL = "\n]\n"


def build(root: Path, spec: EpisodeSpec, task: TaskBase, budget: Budget) -> Path:
    """Write the workspace into `root` and return it. `root` must not exist yet."""
    root.mkdir(parents=True)
    (root / "bin").mkdir()
    (root / "TASK.md").write_text(task_text(spec, budget))
    (root / "PROGRESS.md").write_text("# Progress\n")
    items = task.items("train", seed=spec.seed, count=spec.samples, tier=spec.tier)
    with (root / "samples.jsonl").open("w") as out:
        for item in items:
            out.write(json.dumps({"prompt": item.prompt, "answer": item.answer}) + "\n")
    (root / "tuft.py").write_text(TUFT_PY)
    shutil.copytree(DOCS, root / "docs", ignore=shutil.ignore_patterns("hello_tinker.py", "__pycache__"))
    shutil.copy(DOCS / "hello_tinker.py", root / "hello_tinker.py")
    if spec.workspace == "hinted":
        (root / "starter_rl.py").write_text(STARTER_RL_PY)
    for name, body in (("dev_eval", DEV_EVAL), ("submit", SUBMIT), ("budget", BUDGET)):
        path = root / "bin" / name
        path.write_text(body)
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return root
