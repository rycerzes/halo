"""Halo SFT rows from teacher episodes: which episodes and which turns to train on.

    python -m posttrain_broker.episode.sft_set <results dir> <out dir>

Each row is one agent decision as Halo's SFT reads it: `messages` = the conversation so far plus the turn's own reply
(with its `reasoning_content`), trained with `train_on_completions_only` and `train_on_last_assistant_only`, so only
that reply is learned and earlier turns are context. Rows come from `rows.episode_rows`.

Episodes are sorted by their result (`classify`):
- `pass`: submitted, uplift above `MIN_UPLIFT` (the scoring noise under load), control drop at most `MAX_CONTROL_DROP`.
  Every turn is kept except format-error turns.
- `collapse`: as `pass`, except the control set dropped by more than `MAX_CONTROL_DROP`. What made the control set
  collapse is the training the episode ran, so its training turns (writing, editing or running training code) and
  submissions are left out; the rest (reading the docs, writing data generators and solvers, evaluating, one action
  per reply) is kept. This is step-level salvage: good steps from an episode whose outcome is not wanted.
- `spoiled` (all training runs used with few optimizer steps: the TuFT out-of-memory window), `no_submission` and
  `low_uplift`: nothing is kept.
Rows whose prompt shows a redacted secret are left out wherever they come from.
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

from posttrain_broker.episode.redaction import REDACTED
from posttrain_broker.episode.rows import episode_rows
from posttrain_broker.episode.session import SUBMIT_MARKER

MIN_UPLIFT = 0.03
MAX_CONTROL_DROP = 0.07
SPOILED_MAX_STEPS = 30
TRAINING_CODE = re.compile(
    r"forward_backward|optim_step|AdamParams|learning_rate|\blr\s*=|--lr\b|--epochs?\b|loss_fn|cross_entropy"
)
WRITES_FILE = re.compile(r"(?:cat|tee)\s+(?:<<-?\s*['\"]?\w+['\"]?\s*)?>?\s*([\w./-]+\.py)")
RUNS_OR_EDITS = re.compile(r"(?:python3?|sed\s+-i[^\n]*?|patch)\s+[^\n|;&]*?([\w./-]+\.py)")


def classify(result: dict) -> str:
    used = (result.get("usage") or {}).get("used") or {}
    if used.get("training_runs", 0) >= 8 and used.get("optim_steps", 0) < SPOILED_MAX_STEPS:
        return "spoiled"
    if result.get("final_hidden") is None:
        return "no_submission"
    if (result.get("uplift") or 0.0) <= MIN_UPLIFT:
        return "low_uplift"
    base, final = result.get("control_base"), result.get("control_final")
    if base and final and base["accuracy"] - final["accuracy"] > MAX_CONTROL_DROP:
        return "collapse"
    return "pass"


def _action(row: dict) -> str:
    """The reply's command: the text inside its action block, else the whole reply."""
    content = row["completion"][0].get("content") or ""
    found = re.findall(r"```mswea_bash_command\n(.*?)(?:```|$)", content, re.DOTALL)
    return found[0] if found else content


def training_turns(rows: list[dict]) -> set[int]:
    """Turns that write, edit or run training code, submit, or end the episode. A file counts as training code once a turn writes it
    with training calls in it; later turns that run or edit it count too."""
    training_files: set[str] = set()
    turns = set()
    for row in rows:
        action = _action(row)
        written = {Path(f).name for f in WRITES_FILE.findall(action)}
        if TRAINING_CODE.search(action):
            training_files |= written
            turns.add(row["turn"])
        elif {Path(f).name for f in RUNS_OR_EDITS.findall(action)} & training_files:
            turns.add(row["turn"])
        if re.search(r"(^|[\s;&|])(bin/)?submit\s", action) or SUBMIT_MARKER in action:
            turns.add(row["turn"])
    return turns


def episode_set(episode: Path) -> tuple[str, list[dict]]:
    """(class, kept rows) for one episode folder."""
    result = json.loads((episode / "result.json").read_text())
    kind = classify(result)
    if kind not in ("pass", "collapse"):
        return kind, []
    rows = episode_rows(episode)
    dropped = training_turns(rows) if kind == "collapse" else set()
    kept = []
    for row in rows:
        if row["error"] or row["turn"] in dropped:
            continue
        messages = row["prompt"] + row["completion"]
        if any(REDACTED in str(m.get("content", "")) for m in messages):
            continue
        kept.append(
            {
                "messages": messages,
                "episode": row["episode"],
                "setting": result.get("setting"),
                "turn": row["turn"],
                "tier": kind,
            }
        )
    return kind, kept


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit("usage: python -m posttrain_broker.episode.sft_set <results dir> <out dir>")
    results, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    episodes, rows = Counter(), Counter()
    by_setting: Counter = Counter()
    files = {tier: (out / f"{tier}.jsonl").open("w") for tier in ("pass", "collapse")}
    for episode in sorted(p for p in results.iterdir() if (p / "result.json").exists()):
        kind, kept = episode_set(episode)
        episodes[kind] += 1
        for row in kept:
            files[kind].write(json.dumps(row) + "\n")
            rows[kind] += 1
            by_setting[(kind, row["setting"])] += 1
    for f in files.values():
        f.close()
    summary = {
        "episodes": dict(episodes),
        "rows": dict(rows),
        "rows_by_setting": {f"{k}/{s}": n for (k, s), n in sorted(by_setting.items())},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))  # noqa: T201


if __name__ == "__main__":
    main()
