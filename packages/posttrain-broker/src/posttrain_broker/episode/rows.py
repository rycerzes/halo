"""Training rows from an episode's trajectory: one row per agent decision, built from the exact messages sent.

`python -m posttrain_broker.episode.rows <episode dir> [...] > rows.jsonl`

Each row is a conversational prompt-completion pair: `prompt` is every message the agent's model saw before the
decision (system, task, earlier actions and observations, verbatim), `completion` is the assistant message it
produced. Rows carry the episode's id, turn index, exit status and hidden-split uplift so a later step can filter
them for SFT or attach rewards for offline GRPO. Nothing is re-rendered, so training sees the harness's own
format (contract fidelity).
"""

import json
import sys
from pathlib import Path

_KEEP = ("role", "content", "tool_calls", "tool_call_id", "name")


def _clean(message: dict) -> dict:
    return {k: message[k] for k in _KEEP if message.get(k) is not None}


def rows(trajectory: dict, result: dict | None, episode_id: str) -> list[dict]:
    """Split a mini-swe-agent trajectory into one row per assistant message."""
    messages = [m for m in trajectory["messages"] if m.get("role") != "exit"]
    out = []
    for index, message in enumerate(messages):
        if message.get("role") != "assistant":
            continue
        out.append(
            {
                "episode": episode_id,
                "turn": len(out),
                "prompt": [_clean(m) for m in messages[:index]],
                "completion": [_clean(message)],
                "exit_status": trajectory.get("info", {}).get("exit_status", ""),
                "uplift": None if result is None else result.get("uplift"),
            }
        )
    return out


def episode_rows(directory: Path) -> list[dict]:
    trajectory = json.loads((directory / "trajectory.json").read_text())
    result_path = directory / "result.json"
    result = json.loads(result_path.read_text()) if result_path.exists() else None
    return rows(trajectory, result, directory.name)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        for row in episode_rows(Path(arg)):
            print(json.dumps(row))  # noqa: T201
