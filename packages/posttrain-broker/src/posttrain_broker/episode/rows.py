"""Training rows from an episode's trajectory: one row per agent decision, built from the exact messages sent.

`python -m posttrain_broker.episode.rows <episode dir> [...] > rows.jsonl`

Each row is a conversational prompt-completion pair: `prompt` is every message the agent's model saw before the
decision (system, task, the earlier actions and observations that fit its history limit, verbatim), `completion` is the assistant message it
produced. Rows carry the episode's id, turn index, exit status and hidden-split uplift so a later step can filter
them for SFT or attach rewards for offline GRPO. Assistant messages keep their reasoning as `reasoning_content`, the
key chat templates read (Nemotron 3.5 renders it as `<think>...</think>` and, by default, keeps it only for turns
after the last user message, so the completion's reasoning trains and the history's is dropped). `error` marks a decision whose command failed (non-zero return code)
or raised (for example a timeout), so SFT can mask that turn while keeping the rest of the episode. Nothing is
re-rendered, so training sees the harness's own format (contract fidelity).
"""

import json
import re
import sys
from pathlib import Path

from posttrain_broker.episode.history import visible_history
from posttrain_broker.episode.settings import SETTINGS

_KEEP = ("role", "content", "reasoning_content", "tool_calls", "tool_call_id", "name")
_RETURNCODE = re.compile(r"<returncode>(-?\d+)</returncode>")


def _reasoning(message: dict) -> str | None:
    """The turn's reasoning: kept on the message by mini-swe-agent, else read from the provider's raw response."""
    if message.get("reasoning_content"):
        return message["reasoning_content"]
    choices = ((message.get("extra") or {}).get("response") or {}).get("choices") or [{}]
    raw = choices[0].get("message") or {}
    return raw.get("reasoning_content") or raw.get("reasoning") or None


def _clean(message: dict) -> dict:
    kept = {k: message[k] for k in _KEEP if message.get(k) is not None}
    if message.get("role") == "assistant":
        kept.pop("reasoning_content", None)
        if reasoning := _reasoning(message):
            kept["reasoning_content"] = reasoning
    return kept


def failed(observation: dict | None) -> bool:
    """Whether the observation that followed a decision reports a failed or interrupted command."""
    if observation is None or observation.get("role") not in ("user", "tool"):
        return False
    text = str(observation.get("content", ""))
    match = _RETURNCODE.search(text)
    return "<exception>" in text or (match is not None and int(match.group(1)) != 0)


def rows(trajectory: dict, result: dict | None, episode_id: str) -> list[dict]:
    """Split a mini-swe-agent trajectory into one row per assistant message."""
    messages = [m for m in trajectory["messages"] if m.get("role") != "exit"]
    history_chars = trajectory.get("info", {}).get("config", {}).get("model", {}).get("history_chars", 0)
    out = []
    for index, message in enumerate(messages):
        if message.get("role") != "assistant":
            continue
        out.append(
            {
                "episode": episode_id,
                "turn": len(out),
                "prompt": [_clean(m) for m in visible_history(messages[:index], history_chars)],
                "completion": [_clean(message)],
                "error": failed(messages[index + 1] if index + 1 < len(messages) else None),
                "exit_status": trajectory.get("info", {}).get("exit_status", ""),
                "uplift": None if result is None else result.get("uplift"),
            }
        )
    return out


def episode_rows(directory: Path) -> list[dict]:
    """Rows of one episode folder; none for a held-out setting, which never becomes training data."""
    result_path = directory / "result.json"
    result = json.loads(result_path.read_text()) if result_path.exists() else None
    setting = SETTINGS.get((result or {}).get("setting") or "")
    if setting is not None and setting.role == "heldout":
        return []
    trajectory = json.loads((directory / "trajectory.json").read_text())
    return rows(trajectory, result, directory.name)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        for row in episode_rows(Path(arg)):
            print(json.dumps(row))  # noqa: T201
