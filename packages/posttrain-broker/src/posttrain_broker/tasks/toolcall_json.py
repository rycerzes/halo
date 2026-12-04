"""T2 `toolcall_json`: turn a request into one JSON tool call against a schema given in the prompt.

The split is decided by the tool schema, so dev and hidden items use schemas the train split never shows.
"""

import json
import random
import re

from posttrain_broker.tasks.contract import Grade, Item, TaskBase, find_answer

VERBS = (
    "book",
    "cancel",
    "create",
    "delete",
    "export",
    "fetch",
    "find",
    "list",
    "merge",
    "move",
    "notify",
    "order",
    "publish",
    "rename",
    "reserve",
    "schedule",
    "search",
    "share",
    "translate",
    "update",
)
NOUNS = (
    "account",
    "album",
    "appointment",
    "invoice",
    "file",
    "flight",
    "hotel",
    "issue",
    "meeting",
    "message",
    "order",
    "playlist",
    "post",
    "project",
    "receipt",
    "report",
    "room",
    "shipment",
    "task",
    "ticket",
    "user",
    "video",
    "warehouse",
    "workspace",
    "zone",
)
PARAMS = {
    "string": ("city", "title", "owner", "label", "language", "region", "folder", "email", "tag", "note"),
    "integer": ("count", "limit", "days", "quantity", "priority", "seats", "page", "year"),
    "number": ("price", "weight", "budget", "discount", "rating"),
    "boolean": ("urgent", "public", "archived", "notify_owner", "dry_run"),
    "enum": ("format", "status", "visibility", "unit", "sort_order"),
}
ENUM_VALUES = {
    "format": ("csv", "json", "pdf"),
    "status": ("open", "closed", "pending"),
    "visibility": ("private", "team", "public"),
    "unit": ("kg", "lb", "g"),
    "sort_order": ("asc", "desc", "newest"),
}
WORDS = (
    "berlin",
    "lagos",
    "osaka",
    "quarterly",
    "alpha",
    "orion",
    "maple",
    "harbor",
    "delta",
    "summit",
    "finance",
    "spanish",
    "north",
    "archive",
    "release",
    "budget",
    "kestrel",
    "sapphire",
    "ridge",
    "atlas",
)
PARAMS_PER_TIER = {1: (1, 2), 2: (3, 3), 3: (4, 5)}
_FENCED = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)

_PROMPT = (
    "You can call this tool:\n{schema}\n\nRequest: {request}\n\n"
    'Reply with one tool call as JSON, {{"name": ..., "arguments": {{...}}}}, inside <answer></answer>.'
)


def _value(rng: random.Random, kind: str, name: str) -> object:
    if kind == "string":
        return rng.choice(WORDS)
    if kind == "integer":
        return rng.randint(1, 500)
    if kind == "number":
        return round(rng.uniform(1, 999), 1)
    if kind == "boolean":
        return rng.random() < 0.5
    return rng.choice(ENUM_VALUES[name])


def _phrase(name: str, value: object) -> str:
    if isinstance(value, bool):
        return f"{name.replace('_', ' ')} {'on' if value else 'off'}"
    return f"{name.replace('_', ' ')} {value}"


def _find_call(completion: str) -> tuple[str | None, bool]:
    """Return the tool-call text and whether it was inside answer tags; else the last fenced or bare JSON object."""
    tagged = find_answer(completion)
    if tagged is not None:
        return tagged, True
    fenced = _FENCED.findall(completion)
    if fenced:
        return fenced[-1], False
    start, end = completion.find("{"), completion.rfind("}")
    return (completion[start : end + 1], False) if 0 <= start < end else (None, False)


def _same(expected: object, given: object) -> bool:
    if isinstance(expected, bool) or isinstance(given, bool):
        return expected is given
    if isinstance(expected, int | float) and isinstance(given, int | float):
        return float(expected) == float(given)
    return expected == given


class ToolCallJsonTask(TaskBase):
    """Single tool calls graded on the name and on each argument's value."""

    task_id = "toolcall_json"
    tiers = tuple(PARAMS_PER_TIER)

    def _draw(self, rng: random.Random, tier: int) -> Item:
        verb, noun = rng.choice(VERBS), rng.choice(NOUNS)
        low, high = PARAMS_PER_TIER[tier]
        pool = [(kind, name) for kind, names in PARAMS.items() for name in names]
        params = sorted(rng.sample(pool, rng.randint(low, high)), key=lambda p: p[1])
        properties = {
            name: {"type": "string", "enum": list(ENUM_VALUES[name])} if kind == "enum" else {"type": kind}
            for kind, name in params
        }
        schema = {
            "name": f"{verb}_{noun}",
            "parameters": {"type": "object", "properties": properties, "required": [name for _, name in params]},
        }
        arguments = {name: _value(rng, kind, name) for kind, name in params}
        mentioned = list(arguments.items())
        rng.shuffle(mentioned)
        request = f"Please {verb} the {noun} with " + ", ".join(_phrase(k, v) for k, v in mentioned) + "."
        signature = schema["name"] + "(" + ",".join(f"{name}:{kind}" for kind, name in params) + ")"
        return Item(
            task_id=self.task_id,
            split="train",
            key=signature + json.dumps(arguments, sort_keys=True),
            prompt=_PROMPT.format(schema=json.dumps(schema), request=request),
            answer=json.dumps({"name": schema["name"], "arguments": arguments}, sort_keys=True),
            tier=tier,
            split_key=signature,
        )

    def grade(self, item: Item, completion: str) -> Grade:
        """Correctness reads the call wherever it is; `format` is 1 only for a call inside answer tags."""
        text, tagged = _find_call(completion)
        try:
            call = json.loads(text) if text is not None else None
        except json.JSONDecodeError:
            call = None
        if not isinstance(call, dict) or not isinstance(call.get("arguments"), dict):
            return Grade(correct=0.0, format=0.0, partial=0.0, length_chars=len(completion))
        format_ = float(tagged)
        expected = json.loads(item.answer)
        if call.get("name") != expected["name"]:
            return Grade(correct=0.0, format=format_, partial=0.0, length_chars=len(completion))
        want, got = expected["arguments"], call["arguments"]
        matched = sum(name in got and _same(value, got[name]) for name, value in want.items())
        partial = matched / max(len(want), len(got))
        return Grade(correct=float(partial == 1.0), format=format_, partial=partial, length_chars=len(completion))
