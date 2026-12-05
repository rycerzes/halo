"""Registry of inner tasks by id."""

from posttrain_broker.tasks.contract import Grade, Item, Split, TaskBase, split_of
from posttrain_broker.tasks.kind_shift import KindShifted
from posttrain_broker.tasks.library import (
    ARITHMETIC_CONTROL,
    COUNTDOWN,
    EXECUTION_TRACING,
    HELDOUT_CANDIDATES,
    KNIGHTS_KNAVES,
    STRINGS,
)
from posttrain_broker.tasks.string_transform import StringTransformTask
from posttrain_broker.tasks.toolcall_json import ToolCallJsonTask

TASKS: dict[str, TaskBase] = {
    task.task_id: task
    for task in (
        COUNTDOWN,
        STRINGS,
        KNIGHTS_KNAVES,
        EXECUTION_TRACING,
        ARITHMETIC_CONTROL,
        StringTransformTask(),
        ToolCallJsonTask(),
    )
}

# Screening only: `TASKS` plus the held-out candidates.
SCREENABLE: dict[str, TaskBase] = {**TASKS, **{task.task_id: task for task in HELDOUT_CANDIDATES}}


def kind_shifted(task: TaskBase) -> TaskBase:
    """The hidden and dev version of `task` under a kind shift: other wording (and for strings, other letters)."""
    if isinstance(task, StringTransformTask):
        return StringTransformTask(shifted=True)
    return KindShifted(task)


__all__ = ["SCREENABLE", "TASKS", "Grade", "Item", "Split", "TaskBase", "kind_shifted", "split_of"]
