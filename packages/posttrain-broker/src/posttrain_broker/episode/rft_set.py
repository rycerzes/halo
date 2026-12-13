"""Rejection-sampling SFT rows (RFT, expert iteration): Lightning's own turns from its own episodes that scored well.

    python -m posttrain_broker.episode.rft_set <out dir> <results dir>... [--min-reward 0.05] [--base rows.jsonl ...] \\
        [--tokenizer nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --max-length 16384]

Every earlier round trained a proxy (teacher actions at failures, submit choices v2 already gets right); this one
filters on the episode's own reward (STaR, ReST-EM, SWE-Gym's rejection-sampling fine-tuning). An episode counts when
its agent is Lightning or a model trained from it (`--agents`), its setting is a training setting, and its net reward
(uplift minus `min(0.25, max(0, control drop - 0.07))`, the eval's formula) is above `--min-reward`; one episode's
reward is noisy by about 0.03, so the bar sits above that.

Turns kept from such an episode, each as one row (`messages` = what the model saw, then its reply):
- not a failed command (`rows.failed`), the reply cut to what the harness reads (`dagger_set.harness_form`);
- no pseudo-XML wrapper and no other code block before the action, no think-like tag (`<thinking>`, `</think>`, `<thought_process>`) in the
  text or the reasoning: such replies taught PivotRL round 1 a malformed `</thinking` close
  (`measurements/pivot1.md`);
- of the episode's submits, only the last (the one the reward scored).
The reasoning is the model's own, which keeps its length (SFT on short reasoning shortened v2's). Earlier turns'
reasoning is blank, as in `sft_set`. `--base` adds rows of an earlier set (v2's `dagger123v2`) as they are, so one
config trains the whole recipe from the base model.

Teacher episodes (`--teacher-agents`, e.g. Kimi's `teach3`) pass the same episode and turn filters, but the trained reply
is the student's: `--rationalize DIR` writes `rationalize.jsonl` (each kept turn's state and the teacher's command), for
`deploy/modal/score_labels.py --mode rationalize`, where base Lightning reasons toward the command given as a hint;
`--rationales FILE` reads the result back, and a turn becomes a row only when the student's own reply carries the same
command and its text doesn't mention the hint (`dagger_set.HINT_LEAK`). This is v2's recipe (`dagger_set
--student-replies`) applied to whole well-scored episodes. The history keeps the teacher's earlier replies (first-person
rewritten, episode ids in the eval's arm name), as the student saw them in the row's state.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from posttrain_broker.episode.branch import action_of
from posttrain_broker.episode.dagger_set import FENCE, HINT_LEAK, OTHER_NAMES, TAG_WRAPPER, harness_form
from posttrain_broker.episode.rows import episode_rows
from posttrain_broker.episode.session import SUBMIT_MARKER
from posttrain_broker.episode.settings import SETTINGS
from posttrain_broker.episode.sft_set import (
    NAMES_TEACHER,
    SUBMIT,
    eval_arm_ids,
    first_person,
    in_test,
    token_counter,
    uniform,
)

# Hint words dagger_set.HINT_LEAK misses, read in teach3's rationales: "The command is already provided: ...".
HINT_LEAK_MORE = re.compile(
    r"already (?:been )?(?:provided|given|specified)|command (?:is|was) (?:provided|given|specified)"
    r"|asked me to (?:output|run|give) (?:a|this|that) (?:specific|exact)|output (?:that|this) exact command",
    re.I,
)
THINK_TAG = re.compile(r"<\s*/?\s*(?:think|thought|thinking|thought_process)\b", re.I)
PENALTY_CAP, PENALTY_FREE = 0.25, 0.07


def net_reward(result: dict) -> float:
    """The episode's reward as the eval scores it, from its recorded numbers."""
    if not result.get("submissions") or result.get("uplift") is None:
        return 0.0
    base, final = result.get("control_base"), result.get("control_final")
    drop = base["accuracy"] - final["accuracy"] if base and final else 0.0
    return result["uplift"] - min(PENALTY_CAP, max(0.0, drop - PENALTY_FREE))


def is_submit(content: str) -> bool:
    return bool(SUBMIT.search(content) or SUBMIT_MARKER in content)


def reply_filter(reply: dict) -> tuple[str | None, str]:
    """(the reply's content as the harness reads it, or None; why it was refused)."""
    content, _ = harness_form(reply["content"])
    if content is None:
        return None, "no_action"
    head = content[: content.index(FENCE)]
    if TAG_WRAPPER.search(head):
        return None, "tag_wrapper"
    if "```" in head:
        # another code block before the action: the harness runs only the action block, and several blocks in one
        # reply are base Lightning's first-turn format failure (`measurements/lightning-baseline.md`)
        return None, "extra_block"
    if THINK_TAG.search(content + reply["reasoning_content"]):
        return None, "think_tag"
    if OTHER_NAMES.search(content + reply["reasoning_content"]):
        return None, "names_other_model"
    return content, ""


def episode_set(
    episode: Path, min_reward: float, agents: re.Pattern, teacher: dict | None = None
) -> tuple[str, list[dict], Counter]:
    """(why the episode was skipped or "kept", its rows, rows dropped by reason). `teacher` ({"hints": file or None,
    "rationales": {state: rationale}}) marks a teacher episode (module docstring)."""
    result = json.loads((episode / "result.json").read_text())
    dropped: Counter = Counter()
    if not agents.search(result.get("agent_model") or ""):
        return "other_agent", [], dropped
    setting = SETTINGS.get(result.get("setting") or "")
    if setting is None or setting.role == "heldout":
        return "heldout", [], dropped
    reward = net_reward(result)
    if reward <= min_reward:
        return "low_reward", [], dropped
    rows = episode_rows(episode)
    submits = [r["turn"] for r in rows if not r["error"] and is_submit(r["completion"][0].get("content") or "")]
    kept = []
    for row in rows:
        if row["error"]:
            dropped["failed_command"] += 1
            continue
        reply = uniform(row["completion"][0])
        content, why = reply_filter(reply)
        if content is None:
            dropped[why] += 1
            continue
        if is_submit(content) and row["turn"] != submits[-1]:
            dropped["earlier_submit"] += 1
            continue
        history = [{**m, "reasoning_content": ""} for m in map(uniform, row["prompt"])]
        if teacher is not None:
            history = [
                {k: eval_arm_ids(v) for k, v in m.items()}
                | ({"content": eval_arm_ids(first_person(m["content"])[0])} if m["role"] == "assistant" else {})
                for m in history
            ]
            state = f"{episode.parent.parent.name}/{episode.name}:{row['turn']}"
            command = action_of(content, "stop")
            if teacher.get("hints") is not None:
                teacher["hints"].write(json.dumps({"state": state, "prompt": history, "action": command}) + "\n")
            mine = (teacher.get("rationales") or {}).get(state)
            if not mine:
                dropped["no_rationale"] += 1
                continue
            own, why = reply_filter(
                uniform({"role": "assistant", "content": mine["content"], "reasoning_content": mine["reasoning"]})
            )
            if own is None or (action_of(own, "stop") or "").split() != (command or "").split():
                dropped["student_differs" if own is not None else f"student_{why}"] += 1
                continue
            text = own + mine["reasoning"]
            if HINT_LEAK.search(text) or HINT_LEAK_MORE.search(text) or NAMES_TEACHER.search(text):
                dropped["student_leak"] += 1
                continue
            reply = {"role": "assistant", "content": own, "reasoning_content": mine["reasoning"]}
        else:
            reply = {**reply, "content": content}
        kept.append(
            {
                "messages": [*history, reply],
                "episode": row["episode"],
                "setting": result.get("setting"),
                "turn": row["turn"],
                "reward": round(reward, 4),
            }
        )
    return "kept", kept, dropped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("results", type=Path, nargs="+", help="results folders of one or more batches")
    parser.add_argument("--min-reward", type=float, default=0.05)
    parser.add_argument("--agents", default=r"(?i)lightning", help="regex on result.json's agent_model")
    parser.add_argument("--base", type=Path, nargs="*", default=[], help="rows of an earlier set, as train/test files")
    parser.add_argument("--teacher-agents", default=None, help="regex: these agents' episodes are teacher episodes")
    parser.add_argument("--rationalize", type=Path, default=None, help="write DIR/rationalize.jsonl for teacher turns")
    parser.add_argument("--rationales", type=Path, default=None, help="score_labels --mode rationalize output")
    parser.add_argument("--test-fraction", type=float, default=0.05)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--max-length", type=int, default=None)
    args = parser.parse_args()
    if (args.tokenizer is None) != (args.max_length is None):
        parser.error("--tokenizer and --max-length go together")
    count = token_counter(args.tokenizer) if args.tokenizer else None
    args.out.mkdir(parents=True, exist_ok=True)
    episodes, rows, by_setting = Counter(), Counter(), Counter()
    out = {split: [] for split in ("train", "test")}
    hints = None
    if args.rationalize:
        args.rationalize.mkdir(parents=True, exist_ok=True)
        hints = (args.rationalize / "rationalize.jsonl").open("w")
    rationales = {}
    if args.rationales:
        for line in args.rationales.read_text().splitlines():
            item = json.loads(line) if line.startswith("{") else {}
            if item.get("reasoning") and item.get("content"):
                rationales[item["state"]] = item
    teacher_re = re.compile(args.teacher_agents) if args.teacher_agents else None
    for results in args.results:
        for episode in sorted(p for p in results.iterdir() if (p / "result.json").exists()):
            agent = json.loads((episode / "result.json").read_text()).get("agent_model") or ""
            if teacher_re is not None and teacher_re.search(agent):
                why, kept, dropped = episode_set(
                    episode, args.min_reward, teacher_re, {"hints": hints, "rationales": rationales}
                )
                why = f"teacher_{why}"
            else:
                why, kept, dropped = episode_set(episode, args.min_reward, re.compile(args.agents))
            episodes[why] += 1
            rows.update({f"dropped_{k}": n for k, n in dropped.items()})
            split = "test" if in_test(episode.name, args.test_fraction) else "train"
            for row in kept:
                if count is not None and count(row["messages"]) > args.max_length:
                    rows["dropped_too_long"] += 1
                    continue
                kind = "teacher" if why.startswith("teacher") else "rft"
                out[split].append(
                    {"messages": row["messages"], "source": f"{kind}/{results.parent.name}/{row['episode']}"}
                )
                rows[f"{split}/{kind}"] += 1
                by_setting[row["setting"]] += 1
    if hints is not None:
        hints.close()
    for path in args.base:
        split = "test" if "test" in path.name else "train"
        for line in path.read_text().splitlines():
            row = json.loads(line)
            out[split].append({"messages": [uniform(m) for m in row["messages"]], "source": f"base/{path.stem}"})
            rows[f"{split}/base"] += 1
    for split, items in out.items():
        with (args.out / f"{split}.jsonl").open("w") as f:
            for item in items:
                f.write(json.dumps(item) + "\n")
    summary = {"episodes": dict(episodes), "rows": dict(rows), "rft_rows_by_setting": dict(by_setting)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))  # noqa: T201


if __name__ == "__main__":
    main()
