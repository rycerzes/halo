"""DAgger rows from branched episodes: at each state where teachers branched, the label that made progress.

    python -m posttrain_broker.episode.dagger_set <out dir> <results dir>... [--prefer ultra] [--include-late] \\
        [--reasoning none|teacher] [--test-fraction 0.05] \\
        [--tokenizer nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --max-length 16384]

Reads every episode folder with a `branches.jsonl` (`run.py --branch-teacher`, `branch.py`). Writes:
- `labels.jsonl`: one line per branch point, every teacher's roll with its progress level, and the choice;
- `train.jsonl`, `test.jsonl`: Halo SFT rows (`messages` = the state as the agent saw it, then the chosen teacher's
  first reply), split by whole episode as `sft_set.py` splits them;
- `summary.json`: counts by point kind, setting and teacher, and Kimi vs Ultra on the same states.

The state is rebuilt from the agent's trajectory: every message before its next decision (`turn` assistant messages),
with the history limit the episode ran with, which is what `branch.py` showed the teachers.

A roll's progress level (`progress`), from what its executed steps did:
- 3: it reached a milestone, an optimizer step or a `dev_eval` (the meter moved);
- 2: it ran code (a Python or shell program, not only reading or writing files) with return code 0 and no step
  after that failed;
- 1: every step returned 0 but none ran code;
- 0: a step failed and nothing later succeeded at level 2, or the first reply had no action, failed its static
  checks (`label_probe.check`) or its command failed. The first reply is what is trained, so it must succeed itself;
  a first step that only reads (`budget`, `ls`) still takes the roll's level, a known weakness.
A label is usable at level 2 or more. Return code 0 alone is not progress (`ls` succeeds). The higher level wins; at a
tie the `--prefer`red teacher wins (default ultra: Lightning finds its replies more likely,
`measurements/label-probe.md` in the notes repo). The trained target is the chosen teacher's first reply: its
visible text and action, with no reasoning by default (`--reasoning teacher` keeps the teacher's), its action block
closed and the teacher's name rewritten as in `sft_set.py`. Late points (budget and submit decisions) are left out
unless `--include-late`: a roll of at most 3 steps can't show whether submitting then was right.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from posttrain_broker.episode.history import visible_history
from posttrain_broker.episode.rows import _clean
from posttrain_broker.episode.settings import SETTINGS
from posttrain_broker.episode.sft_set import NAMES_TEACHER, close_fence, first_person, in_test, token_counter, uniform

USABLE = 2
RUNS_CODE = re.compile(r"(?:^|[\s;&|(])(?:python3?|bash|sh|\./[\w.-]+)\s+(?:-[cm]\s|[\w./-]+\.(?:py|sh)\b)", re.M)
OTHER_NAMES = re.compile(r"\b(?:Kimi|Moonshot|Nemotron[- ]3[- ]Ultra)\b")


def runs_code(command: str) -> bool:
    return bool(RUNS_CODE.search(command or ""))


def progress(steps: list[dict]) -> int:
    """The roll's progress level (module docstring)."""
    if not steps or steps[0].get("action") is None:
        return 0
    first = steps[0].get("check") or {}
    if not first.get("format_ok") or first.get("python_ok") is False or first.get("artefacts"):
        return 0
    executed = [s for s in steps if s.get("executed")]
    if not executed or executed[0] is not steps[0] or steps[0]["executed"].get("returncode") != 0:
        return 0
    if any(any(s["executed"].get("used", {}).get(k) for k in ("optim_steps", "dev_evals")) for s in executed):
        return 3
    level, ok_since = 0, True
    for step in executed:
        code = step["executed"].get("returncode")
        if code == 0 and runs_code(step["action"]):
            level, ok_since = 2, True
        elif code != 0:
            ok_since = False
    if level == 2 and ok_since:
        return 2
    if executed and all(s["executed"].get("returncode") == 0 for s in executed):
        return 1
    return 0


def state_messages(trajectory: dict, turn: int) -> list[dict]:
    """What the agent's model saw before its decision number `turn` (0-based): the messages before that assistant
    message, under the episode's history limit."""
    messages = [m for m in trajectory["messages"] if m.get("role") != "exit"]
    starts = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    end = starts[turn] if turn < len(starts) else len(messages)
    history_chars = trajectory.get("info", {}).get("config", {}).get("model", {}).get("history_chars", 0)
    return [_clean(m) for m in visible_history(messages[:end], history_chars)]


def target(step: dict, reasoning: str) -> tuple[dict | None, str]:
    """(the trained assistant message, "" or why it was refused)."""
    content, _ = close_fence(step.get("content") or "")
    content, _ = first_person(content)
    thought = first_person(step.get("reasoning") or "")[0] if reasoning == "teacher" else ""
    if NAMES_TEACHER.search(content + thought) or OTHER_NAMES.search(content + thought):
        return None, "names_teacher"
    return {"role": "assistant", "content": content, "reasoning_content": thought}, ""


def choose(rolls: dict[str, list[dict]], prefer: str) -> tuple[str | None, dict[str, int]]:
    levels = {name: progress(steps) for name, steps in rolls.items()}
    best = max(levels.values(), default=0)
    if best < USABLE:
        return None, levels
    tied = [name for name, level in levels.items() if level == best]
    return (prefer if prefer in tied else sorted(tied)[0]), levels


def episode_points(episode: Path) -> list[dict]:
    """Branch points of one episode: kind, turn, and each teacher's steps."""
    points: dict[tuple, dict] = {}
    for line in (episode / "branches.jsonl").read_text().splitlines():
        record = json.loads(line)
        key = (record["point"], record["turn"])
        points.setdefault(key, {"point": record["point"], "turn": record["turn"], "rolls": {}})
        points[key]["rolls"][record["teacher"]] = record.get("steps") or []
    return list(points.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument("--prefer", default="ultra", help="teacher that wins a tie")
    parser.add_argument("--include-late", action="store_true")
    parser.add_argument("--reasoning", choices=("none", "teacher"), default="none")
    parser.add_argument("--test-fraction", type=float, default=0.05)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--max-length", type=int, default=None)
    args = parser.parse_args()
    if (args.tokenizer is None) != (args.max_length is None):
        parser.error("--tokenizer and --max-length go together")
    count = token_counter(args.tokenizer) if args.tokenizer else None
    args.out.mkdir(parents=True, exist_ok=True)
    stats, by_teacher, pairs = Counter(), Counter(), Counter()
    files = {name: (args.out / f"{name}.jsonl").open("w") for name in ("labels", "train", "test")}
    for results in args.results:
        for episode in sorted(p for p in results.iterdir() if (p / "branches.jsonl").exists()):
            result = json.loads((episode / "result.json").read_text()) if (episode / "result.json").exists() else {}
            setting = result.get("setting", "")
            if SETTINGS.get(setting) and SETTINGS[setting].role == "heldout":
                continue
            trajectory = json.loads((episode / "trajectory.json").read_text())
            split = "test" if in_test(episode.name, args.test_fraction) else "train"
            for point in episode_points(episode):
                stats[f"points/{point['point']}"] += 1
                chosen, levels = choose(point["rolls"], args.prefer)
                for name, level in levels.items():
                    by_teacher[f"{name}/level{level}"] += 1
                if set(levels) >= {"kimi", "ultra"}:
                    k, u = levels["kimi"], levels["ultra"]
                    pairs["kimi_better" if k > u else "ultra_better" if u > k else f"tie_level{k}"] += 1
                record = {"episode": episode.name, "setting": setting, **point, "levels": levels, "chosen": chosen}
                files["labels"].write(json.dumps(record) + "\n")
                if chosen is None:
                    stats["no_usable_label"] += 1
                    continue
                if point["point"] == "late" and not args.include_late:
                    stats["skipped_late"] += 1
                    continue
                message, refused = target(point["rolls"][chosen][0], args.reasoning)
                if message is None:
                    stats[f"dropped_{refused}"] += 1
                    continue
                messages = [*map(uniform, state_messages(trajectory, point["turn"])), message]
                if count is not None and count(messages) > args.max_length:
                    stats["dropped_too_long"] += 1
                    continue
                row = {
                    "messages": messages,
                    "episode": episode.name,
                    "setting": setting,
                    "turn": point["turn"],
                    "point": point["point"],
                    "teacher": chosen,
                    "level": levels[chosen],
                    "batch": results.name,
                }
                files[split].write(json.dumps(row) + "\n")
                stats[f"rows/{split}"] += 1
                stats[f"rows_by_teacher/{chosen}"] += 1
                stats[f"rows_by_setting/{setting}"] += 1
    for handle in files.values():
        handle.close()
    summary = {"stats": dict(sorted(stats.items())), "levels": dict(sorted(by_teacher.items())), "pairs": dict(pairs)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))  # noqa: T201


if __name__ == "__main__":
    main()
