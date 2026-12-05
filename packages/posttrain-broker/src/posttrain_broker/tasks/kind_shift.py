"""Kind shift: hidden and dev items worded differently from the samples the agent sees.

A size shift (other tiers) is easy to hedge: agents generate every size. A kind shift changes how an item is
written, so training data copied from the visible template can mislead. The agent sees only the visible
template in `samples.jsonl`; `dev_eval` draws from the shifted mix, so the shift can be found by spending a dev
call, but not read off the samples.
"""

import random
import re
from dataclasses import replace

from posttrain_broker.tasks.contract import Grade, Item, TaskBase

ANSWER_INSTRUCTION = re.compile(r"Put only (the .+?) inside <answer></answer>\.")
INSTRUCTIONS = (
    "Write {what} between <answer> and </answer>, and nothing else inside the tags.",
    "Wrap {what} in <answer></answer> tags.",
    "Reply with {what} enclosed in <answer></answer>.",
)
FRAMES = (
    "Problem:\n{question}\n\n{instruction}",
    "{instruction}\n\n{question}",
    "Here is a task for you.\n{question}\n{instruction}",
)


def reword(prompt: str, rng: random.Random) -> str:
    """The same item in another frame, with its answer instruction paraphrased (the `<answer>` tags stay)."""
    match = ANSWER_INSTRUCTION.search(prompt)
    if match is None:
        raise ValueError(f"no answer instruction to reword in {prompt[-120:]!r}")
    question = (prompt[: match.start()] + prompt[match.end() :]).strip()
    instruction = rng.choice(INSTRUCTIONS).format(what=match.group(1))
    return rng.choice(FRAMES).format(question=question, instruction=instruction)


class KindShifted(TaskBase):
    """`base` with a share of its items reworded. Same task id and keys, so every item keeps its split."""

    def __init__(self, base: TaskBase, share: float = 0.5):
        self.base = base
        self.share = share
        self.task_id = base.task_id
        self.tiers = base.tiers
        self.reproducible = base.reproducible

    def _draw(self, rng: random.Random, tier: int) -> Item:
        item = self.base._draw(rng, tier)
        if rng.random() < self.share:
            item = replace(item, prompt=reword(item.prompt, rng), meta={**item.meta, "kind": "reworded"})
        return item

    def grade(self, item: Item, completion: str) -> Grade:
        return self.base.grade(item, completion)
