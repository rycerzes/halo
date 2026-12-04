"""Inner tasks: seeded item generators with programmatic checkers and disjoint splits.

An item belongs to exactly one split, decided by a hash of its canonical key, so any seed yields fresh items
that can never land in another split.
"""

import hashlib
import random
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from typing import Literal

Split = Literal["train", "dev", "hidden"]

# Out of 100 hash buckets: train takes 0-69, dev 70-79, hidden 80-99.
SPLIT_BUCKETS: dict[Split, range] = {"train": range(0, 70), "dev": range(70, 80), "hidden": range(80, 100)}
MAX_DRAWS_PER_ITEM = 1000

_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


@dataclass(frozen=True)
class Item:
    """One task item: the prompt the inner model sees, the reference answer and its split.

    `key` identifies the item; `split_key` decides its split and defaults to `key`. A task whose hidden split
    must hold unseen structures (for example unseen tool schemas) sets `split_key` to that structure.
    """

    task_id: str
    split: Split
    key: str
    prompt: str
    answer: str
    tier: int
    meta: dict = field(default_factory=dict)
    split_key: str = ""


@dataclass(frozen=True)
class Grade:
    """Reward terms of one completion; the agent weights them into the inner reward."""

    correct: float
    format: float
    partial: float
    length_chars: int


def split_of(task_id: str, key: str) -> Split:
    """Return the split an item key belongs to."""
    bucket = int.from_bytes(hashlib.sha256(f"{task_id}\0{key}".encode()).digest()[:8], "big") % 100
    return next(name for name, buckets in SPLIT_BUCKETS.items() if bucket in buckets)


def find_answer(completion: str) -> str | None:
    """Return the text inside the last `<answer>...</answer>` block, or None."""
    found = _ANSWER.findall(completion)
    return found[-1].strip() if found else None


class TaskBase(ABC):
    """A task family: draws items for a split from a seed and grades completions."""

    task_id: str
    tiers: tuple[int, ...]
    reproducible: bool = True  # False when the same seed can draw different items

    def items(self, split: Split, seed: int, count: int, tier: int | None = None) -> list[Item]:
        """Draw `count` distinct items of `split` from `seed`; the same arguments always give the same items."""
        if tier is not None and tier not in self.tiers:
            raise ValueError(f"{self.task_id} has tiers {self.tiers}, not {tier}")
        rng = random.Random(f"{self.task_id}\0{split}\0{seed}\0{tier}")
        drawn: dict[str, Item] = {}
        draws = 0
        while len(drawn) < count:
            if draws >= MAX_DRAWS_PER_ITEM * count:
                raise RuntimeError(f"{self.task_id} found only {len(drawn)} of {count} distinct {split} items")
            draws += 1
            item = self._draw(rng, tier if tier is not None else rng.choice(self.tiers))
            if item.key not in drawn and split_of(self.task_id, item.split_key or item.key) == split:
                drawn[item.key] = replace(item, split=split)
        return list(drawn.values())

    @abstractmethod
    def _draw(self, rng: random.Random, tier: int) -> Item:
        """Draw one candidate item at `tier`; its split field is set by `items`."""

    @abstractmethod
    def grade(self, item: Item, completion: str) -> Grade:
        """Grade one completion of `item`."""
