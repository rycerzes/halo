"""DAgger rows from branched episodes: at each state where teachers branched, the label that made progress.

    python -m posttrain_broker.episode.dagger_set <out dir> <results dir>... [--candidates DIR] [--nll scores.jsonl] \\
        [--keep-reasoning ultra] [--other-reasoning drop|empty] [--prefer ultra] [--include-late] \\
        [--test-fraction 0.05] [--tokenizer nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --max-length 16384]

Two passes when the student's likelihood breaks ties: `--candidates DIR` writes every usable label as
`label_probe score` reads it (`states.jsonl`, `labels.jsonl`); score them with the student on vLLM
(`deploy/modal/score_labels.py`), then rerun with `--nll scores.jsonl`.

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
A label is usable at level 2 or more. Among usable labels at one state the order is (AggreVaTe's cost-to-go, then
GRAPE's fit to the student): the higher level; then fewer steps in the roll (a roll that spends a step on `budget`
before training costs more of the clock); then the lower mean NLL per token the student assigns the reply's visible
content (`--nll`); then the `--prefer`red teacher (default ultra: Lightning finds its replies more likely,
`measurements/label-probe.md` in the notes repo). Return code 0 alone is not progress (`ls` succeeds).

`--student-replies` (gate 1's lesson, `measurements/gate1.md`): every chosen action is rationalized, and the trained
reply is the student's own, its reasoning and its visible text, around the teacher's verified command (dropped when
the student's command differs or its text mentions the hint). Every target is cut to what the harness reads (text,
then the action block, nothing after) and refused when the text before the action is a pseudo-tag wrapper
(`<reasoning>...</reasoning>`).

Otherwise the trained target is the chosen teacher's first reply: its visible text and action, its action block closed and the
teacher's name rewritten as in `sft_set.py`. Its reasoning: a teacher in `--keep-reasoning` (default ultra, the
student's own family) keeps its reasoning; for any other teacher the row is dropped (`--other-reasoning drop`, the
default) or kept with empty reasoning (`empty`). Lightning is a reasoning model and its template renders empty
reasoning as `<think></think>`; trained on such rows a reasoning model learns to stop reasoning (Crusoe, "Preserving
the trace", 2026: valid reasoning 100% -> 0% on Qwen3-4B-Thinking), and Kimi's reasoning cost Lightning 3.84
nats/token in arm A. The summary reports the share of rows with empty reasoning. `--other-reasoning
rationalize` keeps those rows with the student's own reasoning for the chosen action (STaR's rationalization:
`--rationalize DIR` writes `rationalize.jsonl`, `deploy/modal/score_labels.py --mode rationalize` has the student
reason towards the action given as a hint, and `--rationales FILE` reads back the reasoning whose action matched; the
trained row holds no hint); without a matching rationale the row is dropped. `pivot.jsonl` lists the states with no
usable label, for offline PivotRL (SCoRe's hard-to-teach states go to RL). Late points (budget and submit
decisions) are left out unless `--include-late`: a roll of at most 3 steps can't show whether submitting then was
right.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from posttrain_broker.episode.branch import action_of
from posttrain_broker.episode.history import visible_history
from posttrain_broker.episode.rows import _clean
from posttrain_broker.episode.settings import SETTINGS
from posttrain_broker.episode.sft_set import NAMES_TEACHER, close_fence, first_person, in_test, token_counter, uniform

USABLE = 2
RUNS_CODE = re.compile(r"(?:^|[\s;&|(])(?:python3?|bash|sh|\./[\w.-]+)\s+(?:-[cm]\s|[\w./-]+\.(?:py|sh)\b)", re.M)
# "The user wants me to" opens 16.6% of rationalized replies, 0.9% of Lightning's own turns: the hint showing.
HINT_LEAK = re.compile(
    r"\bhint\b|given command|provided command|exactly this|asking me to provide|told to (?:run|use)|suggested command|the user (?:wants|asked|is asking)",
    re.I,
)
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


FENCE = "```mswea_bash_command"
TAG_WRAPPER = re.compile(r"<([a-zA-Z_][\w-]*)>.*?</\1>", re.S)


def harness_form(content: str) -> tuple[str | None, bool]:
    """(the reply as the harness reads it: the text before the action, then the action block, nothing after; whether
    anything after the block was cut). None when the reply holds no single action. Text after the action taught
    gate 1's model to write on after its command, including the output it expected (`measurements/gate1.md`)."""
    content, _ = close_fence(content)
    command = action_of(content, "stop")
    if command is None:
        return None, False
    head = content[: content.index(FENCE)]
    rebuilt = f"{head}{FENCE}\n{command}\n```"
    tail = content[content.index(FENCE) :].split("\n```", 1)[1] if "\n```" in content[content.index(FENCE) :] else ""
    return rebuilt, bool(tail.strip())


def target(step: dict, keep_reasoning: bool) -> tuple[dict | None, str, bool]:
    """(the trained assistant message, "" or why it was refused, whether text after the action was cut)."""
    content, cut = harness_form(step.get("content") or "")
    if content is None:
        return None, "no_action", False
    if TAG_WRAPPER.search(content[: content.index(FENCE)]):
        return None, "tag_wrapper", cut
    content, _ = first_person(content)
    thought = first_person(step.get("reasoning") or "")[0] if keep_reasoning else ""
    if NAMES_TEACHER.search(content + thought) or OTHER_NAMES.search(content + thought):
        return None, "names_teacher", cut
    return {"role": "assistant", "content": content, "reasoning_content": thought}, "", cut


def state_id(episode: str, point: dict) -> str:
    return f"{episode}:{point['point']}:{point['turn']}"


def choose(
    rolls: dict[str, list[dict]], prefer: str, nll: dict[str, float] | None = None
) -> tuple[str | None, dict[str, int]]:
    """(the chosen teacher or None, each teacher's level), in the order of the module docstring."""
    levels = {name: progress(steps) for name, steps in rolls.items()}
    usable = [name for name, level in levels.items() if level >= USABLE]
    if not usable:
        return None, levels
    nll = nll or {}

    def key(name: str) -> tuple:
        return (-levels[name], len(rolls[name]), nll.get(name, float("inf")), name != prefer, name)

    return min(usable, key=key), levels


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
    parser.add_argument("--keep-reasoning", action="append", default=None, help="teachers whose reasoning trains")
    parser.add_argument("--other-reasoning", choices=("drop", "empty", "rationalize"), default="drop")
    parser.add_argument("--rationalize", type=Path, default=None, help="write the hint prompts for rationalization")
    parser.add_argument("--rationales", type=Path, default=None, help="`score_labels --mode rationalize` output")
    parser.add_argument(
        "--student-replies",
        action="store_true",
        help="every chosen action is rationalized: the trained reply is the student's own (reasoning and text) "
        "around the teacher's verified command",
    )
    parser.add_argument("--candidates", type=Path, default=None, help="write usable labels for `label_probe score`")
    parser.add_argument("--nll", type=Path, default=None, help="`label_probe score` output for those candidates")
    parser.add_argument("--test-fraction", type=float, default=0.05)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--max-length", type=int, default=None)
    args = parser.parse_args()
    if (args.tokenizer is None) != (args.max_length is None):
        parser.error("--tokenizer and --max-length go together")
    count = token_counter(args.tokenizer) if args.tokenizer else None
    keep = set(args.keep_reasoning or ["ultra"])
    nll: dict[str, dict[str, float]] = {}
    if args.nll:
        for line in args.nll.read_text().splitlines():
            if line.startswith("{"):
                score = json.loads(line)
                nll.setdefault(score["state"], {})[score["teacher"]] = score["content_nll"]
    rationales: dict[str, dict] = {}
    if args.rationales:
        for line in args.rationales.read_text().splitlines():
            # a rationale that mentions the hint isn't trained
            item = json.loads(line) if line.startswith("{") else {}
            text = (item.get("reasoning") or "") + (item.get("content") or "")
            if item.get("reasoning") and not HINT_LEAK.search(text):
                rationales[item["state"]] = item
    hints = None
    if args.rationalize:
        args.rationalize.mkdir(parents=True, exist_ok=True)
        hints = (args.rationalize / "rationalize.jsonl").open("w")
    candidates = None
    if args.candidates:
        args.candidates.mkdir(parents=True, exist_ok=True)
        candidates = {n: (args.candidates / f"{n}.jsonl").open("w") for n in ("states", "labels")}
    args.out.mkdir(parents=True, exist_ok=True)
    stats, by_teacher, pairs = Counter(), Counter(), Counter()
    reasoning_chars: list[int] = []
    files = {name: (args.out / f"{name}.jsonl").open("w") for name in ("labels", "train", "test", "pivot")}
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
                sid = state_id(episode.name, point)
                chosen, levels = choose(point["rolls"], args.prefer, nll.get(sid))
                usable = [name for name, level in levels.items() if level >= USABLE]
                if candidates is not None and usable:
                    prompt = [*map(uniform, state_messages(trajectory, point["turn"]))]
                    candidates["states"].write(json.dumps({"state": sid, "prompt": prompt}) + "\n")
                    for name in usable:
                        first = point["rolls"][name][0]
                        label = {
                            "state": sid,
                            "teacher": name,
                            "content": first.get("content") or "",
                            "check": first.get("check") or {"format_ok": True},
                        }
                        candidates["labels"].write(json.dumps(label) + "\n")
                    stats["candidate_states"] += 1
                    stats["candidate_ties"] += len(usable) > 1
                for name, level in levels.items():
                    by_teacher[f"{name}/level{level}"] += 1
                if set(levels) >= {"kimi", "ultra"}:
                    k, u = levels["kimi"], levels["ultra"]
                    pairs["kimi_better" if k > u else "ultra_better" if u > k else f"tie_level{k}"] += 1
                record = {
                    "episode": episode.name,
                    "setting": setting,
                    "state": sid,
                    **point,
                    "levels": levels,
                    "nll": nll.get(sid),
                    "chosen": chosen,
                }
                files["labels"].write(json.dumps(record) + "\n")
                if chosen is None:
                    stats["no_usable_label"] += 1
                    pivot = {
                        "state": sid,
                        "episode": episode.name,
                        "setting": setting,
                        "point": point["point"],
                        "turn": point["turn"],
                        "prompt": [*map(uniform, state_messages(trajectory, point["turn"]))],
                    }
                    files["pivot"].write(json.dumps(pivot) + "\n")
                    continue
                if point["point"] == "late" and not args.include_late:
                    stats["skipped_late"] += 1
                    continue
                if not args.student_replies and chosen not in keep and args.other_reasoning == "drop":
                    stats[f"dropped_reasoning_policy/{chosen}"] += 1
                    continue
                first = point["rolls"][chosen][0]
                if args.student_replies or (chosen not in keep and args.other_reasoning == "rationalize"):
                    if hints is not None:
                        prompt = [*map(uniform, state_messages(trajectory, point["turn"]))]
                        hints.write(json.dumps({"state": sid, "prompt": prompt, "action": first["action"]}) + "\n")
                        stats["rationalize_requests"] += 1
                    if sid not in rationales:
                        stats[f"dropped_no_rationale/{chosen}"] += 1
                        continue
                    mine = rationales[sid]
                    first = {**first, "reasoning": mine["reasoning"]}
                    if args.student_replies and mine.get("content"):
                        own = action_of(close_fence(mine["content"])[0], "stop")
                        if own is None or own.split() != (first.get("action") or "").split():
                            stats["dropped_student_action_differs"] += 1
                            continue
                        first["content"] = mine["content"]
                    stats["rows_rationalized"] += 1
                keep_thought = chosen in keep or args.student_replies or args.other_reasoning == "rationalize"
                message, refused, cut = target(first, keep_thought)
                stats["cut_after_action"] += cut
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
                stats["rows_empty_reasoning"] += not message["reasoning_content"]
                reasoning_chars.append(len(message["reasoning_content"]))
    for handle in [*files.values(), *(candidates or {}).values(), *([hints] if hints else [])]:
        handle.close()
    rows = stats["rows/train"] + stats["rows/test"]
    summary = {
        "stats": dict(sorted(stats.items())),
        "levels": dict(sorted(by_teacher.items())),
        "pairs": dict(pairs),
        "empty_reasoning_share": round(stats["rows_empty_reasoning"] / rows, 3) if rows else None,
        "reasoning_chars_median": sorted(reasoning_chars)[len(reasoning_chars) // 2] if reasoning_chars else None,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))  # noqa: T201


if __name__ == "__main__":
    main()
