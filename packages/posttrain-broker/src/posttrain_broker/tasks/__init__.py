"""Registry of inner tasks by id."""

from posttrain_broker.tasks.contract import Grade, Item, Split, TaskBase, split_of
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

__all__ = ["SCREENABLE", "TASKS", "Grade", "Item", "Split", "TaskBase", "split_of"]
