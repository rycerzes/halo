"""Inner tasks backed by published generators and scorers: reasoning-gym (Apache-2.0) and Reasoning Core (MIT).

Each family draws items from the library with a seed and scores answers with the library's own scorer. Our
hash-assigned splits sit on top, so a library item belongs to one split only. reasoning-gym items are reproducible per
seed; Reasoning Core items are fresh but not reproducible per seed, so callers keep the items they drew.
"""

import random
from dataclasses import dataclass, field

import reasoning_core
import reasoning_gym

from posttrain_broker.tasks.contract import Grade, Item, TaskBase, find_answer

ANSWER_INSTRUCTION = "\n\nPut only the final answer inside <answer></answer>."


@dataclass(frozen=True)
class GymSource:
    """One reasoning-gym dataset and its generator settings per tier."""

    name: str
    tiers: dict[int, dict] = field(default_factory=lambda: {1: {}})


class ReasoningGymTask(TaskBase):
    """A family of reasoning-gym datasets; each item comes from one of them, scored by reasoning-gym."""

    def __init__(self, task_id: str, sources: tuple[GymSource, ...]):
        self.task_id = task_id
        self.sources = sources
        self.tiers = tuple(sorted({tier for source in sources for tier in source.tiers}))
        self._scorers = {source.name: reasoning_gym.get_score_answer_fn(source.name) for source in sources}

    def _draw(self, rng: random.Random, tier: int) -> Item:
        candidates = [s for s in self.sources if tier in s.tiers]
        source = rng.choice(candidates)
        entry = reasoning_gym.create_dataset(source.name, size=1, seed=rng.randrange(2**31), **source.tiers[tier])[0]
        return Item(
            task_id=self.task_id,
            split="train",
            key=f"{source.name}:{entry['question']}",
            prompt=entry["question"] + ANSWER_INSTRUCTION,
            answer=str(entry["answer"]),
            tier=tier,
            meta={"source": source.name, "entry": entry},
        )

    def grade(self, item: Item, completion: str) -> Grade:
        given = find_answer(completion)
        if given is None:
            return Grade(correct=0.0, format=0.0, partial=0.0, length_chars=len(completion))
        score = float(self._scorers[item.meta["source"]](given, item.meta["entry"]))
        return Grade(correct=float(score >= 1.0), format=1.0, partial=score, length_chars=len(completion))


class ReasoningCoreTask(TaskBase):
    """A family of Reasoning Core tasks, scored by Reasoning Core's task-native scorers."""

    tiers = (1,)
    reproducible = False

    def __init__(self, task_id: str, names: tuple[str, ...]):
        self.task_id = task_id
        self.names = names
        self._generators = {name: reasoning_core.get_task(name) for name in names}

    def _draw(self, rng: random.Random, tier: int) -> Item:
        name = rng.choice(self.names)
        entry = self._generators[name].generate_example()
        return Item(
            task_id=self.task_id,
            split="train",
            key=f"{name}:{entry.prompt}",
            prompt=entry.prompt + ANSWER_INSTRUCTION,
            answer=str(entry.answer),
            tier=tier,
            meta={"source": name, "entry": entry},
        )

    def grade(self, item: Item, completion: str) -> Grade:
        given = find_answer(completion)
        if given is None:
            return Grade(correct=0.0, format=0.0, partial=0.0, length_chars=len(completion))
        score = float(reasoning_core.score_answer(given, item.meta["entry"]))
        return Grade(correct=float(score >= 1.0), format=1.0, partial=score, length_chars=len(completion))


COUNTDOWN = ReasoningGymTask(
    "rg_countdown",
    (
        GymSource(
            "countdown",
            {
                1: {"min_numbers": 3, "max_numbers": 3},
                2: {"min_numbers": 4, "max_numbers": 4},
                3: {"min_numbers": 5, "max_numbers": 6},
            },
        ),
    ),
)
STRINGS = ReasoningGymTask(
    "rg_strings",
    (
        GymSource(
            "spell_backward", {1: {"min_word_len": 3, "max_word_len": 6}, 2: {"min_word_len": 7, "max_word_len": 12}}
        ),
        GymSource("letter_counting", {1: {"min_words": 3, "max_words": 6}, 2: {"min_words": 8, "max_words": 15}}),
        GymSource("word_sorting", {1: {"min_words": 3, "max_words": 5}, 2: {"min_words": 6, "max_words": 10}}),
    ),
)
KNIGHTS_KNAVES = ReasoningGymTask(
    "rg_knights_knaves",
    (GymSource("knights_knaves", {1: {"n_people": 2}, 2: {"n_people": 3}, 3: {"n_people": 4}}),),
)
ARITHMETIC_CONTROL = ReasoningGymTask("rg_arithmetic_control", (GymSource("basic_arithmetic"),))
EXECUTION_TRACING = ReasoningCoreTask(
    "rc_execution",
    ("controlled_code_execution", "finite_automaton_execution", "systems_trace", "string_transduction"),
)

# Held-out candidates, screened for base accuracy before one is chosen. Not in the training registry.
# Near: reasoning-gym generators of a different skill from the training families. Far: Reasoning Core tasks.
# Excluded after a local check: reasoning-gym propositional_logic (its reference answer scores 0) and Reasoning Core
# table_qa (about 37 s to draw one item).
HELDOUT_CANDIDATES: tuple[TaskBase, ...] = (
    *(
        ReasoningGymTask(f"ho_{name}", (GymSource(name),))
        for name in (
            "family_relationships",
            "calendar_arithmetic",
            "time_intervals",
            "base_conversion",
            "syllogism",
            "shortest_path",
            "caesar_cipher",
            "gsm_symbolic",
            "course_schedule",
            "bitwise_arithmetic",
        )
    ),
    *(
        ReasoningCoreTask(f"ho_rc_{name}", (name,))
        for name in (
            "set_expression",
            "graph_successors",
            "arithmetics",
            "equation_system",
            "sequential_induction",
            "regex_following",
        )
    ),
)
