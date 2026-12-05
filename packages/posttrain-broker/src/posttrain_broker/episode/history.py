"""Which messages of an episode the agent's model sees on each call.

An episode runs 20-60 actions and the conversation grows with each one, past the 8-16k-token rows the policy's
Halo training is sized for. `visible_history` keeps the system prompt, the task and
as many of the latest actions with their observations as fit in `max_chars`, and tells the agent how many it no
longer sees. The model applies it before every call and `rows.py` applies it again when it builds training rows,
so a row is exactly what the model was shown.
"""

OMITTED_NOTE = (
    "\n\n[{count} earlier actions and their outputs are not shown, to keep the conversation short. Your notes are "
    "in PROGRESS.md, and the files you wrote are still in the workspace.]"
)


def _chars(message: dict) -> int:
    return len(str(message.get("content") or ""))


def visible_history(messages: list[dict], max_chars: int) -> list[dict]:
    """The messages to send: system and task, then the latest turns that fit in `max_chars` characters of content.

    The kept turns start at an assistant message, so roles still alternate after the task, and the last turn is
    always kept, even when it alone is longer than `max_chars`. `max_chars <= 0` keeps everything.
    """
    if max_chars <= 0 or len(messages) <= 2:
        return messages
    head, turns = messages[:2], messages[2:]
    starts = [i for i, m in enumerate(turns) if m.get("role") == "assistant"]
    if not starts:
        return messages
    start = starts[-1]
    for candidate in starts:
        if sum(_chars(m) for m in turns[candidate:]) <= max_chars:
            start = candidate
            break
    if start == 0:
        return messages
    omitted = sum(1 for m in turns[:start] if m.get("role") == "assistant")
    task = {**head[1], "content": str(head[1].get("content") or "") + OMITTED_NOTE.format(count=omitted)}
    return [head[0], task, *turns[start:]]
