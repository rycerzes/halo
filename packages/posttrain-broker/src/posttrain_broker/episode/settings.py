"""The episode settings we train and evaluate on, by name (`run.py --setting <name>`).

Chosen from the Dec 5 screens and the task review (notes `model-switch-2026-12-05/04-task-set-review.md`). Dropped
there: the tight-budget variants (timeouts for every agent), countdown with a size-shifted hidden test (the teacher
fell below the base agent), rg_strings (format-only gain), course_schedule (a 50% guessing floor) and syllogism (too
easy; it is the retention control set instead). `heldout` settings are never used for teacher episodes, training
rows or checkpoint choice.
"""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Setting:
    task: str
    tier: int | None = None
    hidden_tiers: tuple[int | None, ...] | None = None
    hidden_shift: Literal["none", "kind"] = "none"
    max_tokens: int = 512
    role: Literal["train", "heldout"] = "train"


SETTINGS: dict[str, Setting] = {
    # Size shift: the hidden test has larger instances than the samples.
    "kk_shift": Setting("rg_knights_knaves", tier=1, hidden_tiers=(1, 2, 3)),
    # Answer cap: long chains of thought are cut off, so the agent trades accuracy against length.
    "kk_cap": Setting("rg_knights_knaves", tier=1, hidden_tiers=(1, 2), max_tokens=128),
    "cd_t1": Setting("rg_countdown", tier=1),
    # Kind shift: other wording (and for strings, other letters) on the hidden test.
    "cal_kind": Setting("ho_calendar_arithmetic", hidden_shift="kind"),
    "st_kind": Setting("string_transform", tier=1, hidden_tiers=(1, 2, 3), hidden_shift="kind"),
    # Held-out families: near (another reasoning-gym skill) and far (another generator library).
    "base_near": Setting("ho_base_conversion", role="heldout"),
    "rc_far": Setting("ho_rc_arithmetics", role="heldout"),
}
