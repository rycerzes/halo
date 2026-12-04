"""Registry of inner tasks by id."""

from posttrain_broker.tasks.contract import Grade, Item, Split, TaskBase, split_of
from posttrain_broker.tasks.string_transform import StringTransformTask
from posttrain_broker.tasks.toolcall_json import ToolCallJsonTask

TASKS: dict[str, TaskBase] = {task.task_id: task for task in (StringTransformTask(), ToolCallJsonTask())}

__all__ = ["TASKS", "Grade", "Item", "Split", "TaskBase", "split_of"]
