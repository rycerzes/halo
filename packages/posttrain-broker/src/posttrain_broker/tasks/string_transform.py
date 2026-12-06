"""T1 `string_transform`: reverse, sort or count letters in a short string.

Copying the input is never a correct answer: reverse draws no palindromes and sort draws no sorted strings.
`shifted=True` is its kind shift (`kind_shift.py`): half the strings are uppercase and half the questions are
paraphrased, so a quarter of the items look like the samples.
"""

import random
import string

from posttrain_broker.tasks.contract import Grade, Item, TaskBase, find_answer

LENGTHS = {1: (4, 6), 2: (7, 10), 3: (11, 16)}
MAX_COUNT = {1: 3, 2: 4, 3: 5}  # count answers are drawn uniformly from 0..MAX_COUNT[tier]
OPS = ("reverse", "sort", "count")

_PROMPTS = {
    "reverse": "Reverse the string '{s}'. Put only the reversed string inside <answer></answer>.",
    "sort": "Sort the letters of '{s}' in alphabetical order. Put only the sorted string inside <answer></answer>.",
    "count": "How many times does the letter '{c}' appear in '{s}'? Put only the number inside <answer></answer>.",
}


_SHIFTED_PROMPTS = {
    "reverse": "Write '{s}' backwards. Put only the reversed string inside <answer></answer>.",
    "sort": "Arrange the letters of '{s}' from first to last in the alphabet. Put only the sorted string inside "
    "<answer></answer>.",
    "count": "Count the occurrences of '{c}' in '{s}'. Put only the number inside <answer></answer>.",
}


def _solve(op: str, s: str, c: str) -> str:
    if op == "reverse":
        return s[::-1]
    if op == "sort":
        return "".join(sorted(s))
    return str(s.count(c))


def _position_match(expected: str, given: str) -> float:
    return sum(a == b for a, b in zip(expected, given, strict=False)) / max(len(expected), len(given))


class StringTransformTask(TaskBase):
    """Short string transforms with exact-match grading and a per-character partial term."""

    task_id = "string_transform"
    tiers = tuple(LENGTHS)

    def __init__(self, shifted: bool = False):
        self.shifted = shifted

    def _draw(self, rng: random.Random, tier: int) -> Item:
        op = rng.choice(OPS)
        low, high = LENGTHS[tier]
        alphabet = string.ascii_uppercase if self.shifted and rng.random() < 0.5 else string.ascii_lowercase
        prompts = _SHIFTED_PROMPTS if self.shifted and rng.random() < 0.5 else _PROMPTS
        length = rng.randint(low, high)
        if op == "count":
            # Draw the count first, so answers spread over 0..MAX_COUNT[tier]; picking a letter of a random string
            # made "1" the answer 75% of the time, a constant guess that beat the base model.
            c = rng.choice(alphabet)
            k = rng.randint(0, MAX_COUNT[tier])
            chars = [c] * k + rng.choices(alphabet.replace(c, ""), k=length - k)
            rng.shuffle(chars)
            s = "".join(chars)
        else:
            c = ""
            while True:
                s = "".join(rng.choices(alphabet, k=length))
                if _solve(op, s, "") != s:
                    break
        return Item(
            task_id=self.task_id,
            split="train",
            key=f"{op}:{s}:{c}",
            prompt=prompts[op].format(s=s, c=c),
            answer=_solve(op, s, c),
            tier=tier,
            meta={"op": op},
        )

    def grade(self, item: Item, completion: str) -> Grade:
        given = find_answer(completion)
        if given is None:
            return Grade(correct=0.0, format=0.0, partial=0.0, length_chars=len(completion))
        if item.meta["op"] == "count":
            partial = (
                1.0
                if given == item.answer
                else 0.5
                if given.isdigit() and abs(int(given) - int(item.answer)) == 1
                else 0.0
            )
        else:
            partial = _position_match(item.answer, given) if given else 0.0
        return Grade(correct=float(given == item.answer), format=1.0, partial=partial, length_chars=len(completion))
