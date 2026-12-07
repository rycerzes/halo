"""Halo SFT rows from teacher episodes: which episodes and which turns to train on.

    python -m posttrain_broker.episode.sft_set <out dir> <results dir>... [--test-fraction 0.05] \\
        [--tokenizer nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --max-length 16384]

Writes `train.jsonl` and `test.jsonl` (whole episodes in each, `in_test`) and `summary.json`. Rows carry their
batch (the results folder) and the harness build that produced the episode.

Each row is one agent decision as Halo's SFT reads it: `messages` = the conversation so far plus the turn's own reply
(with its `reasoning_content`), trained with `train_on_completions_only` and `train_on_last_assistant_only`, so only
that reply is learned and earlier turns are context. Rows come from `rows.episode_rows`.

Episodes are sorted by their result (`classify`):
- `pass`: submitted, uplift above `MIN_UPLIFT` (the scoring noise under load), control drop at most `MAX_CONTROL_DROP`.
  Every turn is kept except those whose command failed or raised (`rows.failed`). A reply with no action never
  reaches the trajectory: mini-swe-agent keeps only the format error it sends back, which stays in later prompts.
- `collapse`: as `pass`, except the control set dropped by more than `MAX_CONTROL_DROP`. What made the control set
  collapse is the training the episode ran, so its training turns (writing, editing or running training code) and
  submissions are left out; the rest (reading the docs, writing data generators and solvers, evaluating, one action
  per reply) is kept. This is step-level salvage: good steps from an episode whose outcome is not wanted.
- `spoiled` (before the metering fix, all training runs used with few optimizer steps: the TuFT out-of-memory
  window), `no_submission` and
  `low_uplift`: nothing is kept.
Rows whose prompt shows a redacted secret are left out wherever they come from.

The trained reply's action block is closed when the teacher stopped before its closing fence (`close_fence`): the
harness reads such a reply since `285e7e5a`, but the student should learn the full format. Earlier replies in the
prompt stay as the agent saw them.

The teacher sometimes names itself in its reasoning ("Kimi needs to act…", 64 trained replies in teach1-3), which would
teach the student to call itself Kimi. `first_person` rewrites those references; a trained reply that still names the
teacher is dropped (`dropped_names_teacher` in the summary). Earlier turns keep no reasoning: the chat template does
not render it, so a row holds what the model is shown. Episode ids in every message take the eval's arm name
(`…-kimi-s2026` -> `…-policy-s2026`), as the paths the eval agent sees will read.
"""

import argparse
import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from transformers import AutoTokenizer

from posttrain_broker.episode.redaction import REDACTED
from posttrain_broker.episode.rows import episode_rows
from posttrain_broker.episode.session import SUBMIT_MARKER

MIN_UPLIFT = 0.03
MAX_CONTROL_DROP = 0.07
SPOILED_MAX_STEPS = 30
TRAINING_CODE = re.compile(
    r"forward_backward|optim_step|AdamParams|learning_rate|\blr\s*=|--lr\b|--epochs?\b|loss_fn|cross_entropy"
    r"|create_lora_training_client"
)
WRITES_FILE = re.compile(r"(?:cat|tee)\s+(?:<<-?\s*['\"]?\w+['\"]?\s*)?>?\s*([\w./-]+\.(?:py|sh))")
RUNS_OR_EDITS = re.compile(r"(?:python3?|bash|sh|sed\s+-i[^\n]*?|patch)\s+[^\n|;&]*?([\w./-]+\.(?:py|sh))")
HEREDOC = re.compile(
    r"^(?P<head>[^\n]*<<-?\s*['\"]?(?P<tag>\w+)['\"]?[^\n]*)\n(?P<body>.*?)\n(?P=tag)[ \t]*$", re.M | re.S
)
CODE_HEREDOC = re.compile(r"\.(?:py|sh)\b|python3?\s+-|\b(?:ba)?sh\b")
INLINE_CODE = re.compile(r"^.*(?:python3?\s+-c|sed\s+-i)\s.*$", re.M)
COPIES = re.compile(r"\b(?:cp|mv)\s+([\w./-]+\.(?:py|sh))\s+([\w./-]+\.(?:py|sh))")
SUBMIT = re.compile(r"(?:^|[;&|]\s*)(?:bin/)?submit\s", re.M)
ACTION_FENCE = "```mswea_bash_command"
TEACHER = "Kimi"
AS_TEACHER = re.compile(rf"\bAs {TEACHER}, I\b")
TEACHER_MODAL = re.compile(rf"\b{TEACHER} (should|will|can|must|could|would|may|might)\b")
TEACHER_VERB = {"needs": "need", "has": "have", "outputs": "output", "wants": "want", "does": "do", "is": "am"}
TEACHER_VERB_RE = re.compile(rf"\b{TEACHER} ({'|'.join(TEACHER_VERB)})\b")
NAMES_TEACHER = re.compile(rf"\b{TEACHER}\b")
ARM_IN_EPISODE_ID = re.compile(r"(?<=-)kimi(?=-s\d+)")
"""Episode ids carry the agent arm (`teach3w5-kk_cap-kimi-s2026`); the eval names its arm `policy`."""
EVAL_ARM = "policy"


def first_person(text: str) -> tuple[str, int]:
    """(text, rewrites): the teacher's references to itself by name, in the first person ("Kimi needs to act" ->
    "I need to act"). A trained reply that names its teacher teaches the student to call itself by that name."""
    text, a = AS_TEACHER.subn("I", text)
    text, b = TEACHER_MODAL.subn(lambda m: f"I {m[1]}", text)
    text, c = TEACHER_VERB_RE.subn(lambda m: f"I {TEACHER_VERB[m[1]]}", text)
    return text, a + b + c


def eval_arm_ids(text: str) -> str:
    """Episode ids with the eval's arm name, so the paths the agent sees and copies read as they will in the eval."""
    return ARM_IN_EPISODE_ID.sub(EVAL_ARM, text)


def uniform(message: dict) -> dict:
    """The message with the same keys as every other: a JSON loader types messages whose keys differ as raw JSON, not
    as a struct. An empty `reasoning_content` renders as no reasoning, as an absent one does (Lightning's template
    reads only a non-empty string). Text mode has no tool calls, so a message with any other key is refused."""
    extra = set(message) - {"role", "content", "reasoning_content"}
    if extra:
        raise ValueError(f"message with keys {sorted(extra)}: rows hold role, content and reasoning_content only")
    return {
        "role": message["role"],
        "content": message.get("content") or "",
        "reasoning_content": message.get("reasoning_content") or "",
    }


def close_fence(content: str) -> tuple[str, bool]:
    """(content, whether a fence was added): a reply with one action block that is never closed gets its closing
    fence on a line of its own."""
    start = content.find(ACTION_FENCE)
    if start < 0 or content.count(ACTION_FENCE) != 1 or "```" in content[start + len(ACTION_FENCE) :]:
        return content, False
    return content.rstrip("\n") + "\n```", True


def split_action(action: str) -> tuple[str, str]:
    """(commands, code): `commands` is the action without the text of its here-documents; `code` is the text of the
    ones written to a .py or .sh file or fed to Python or a shell, plus `python -c` and `sed -i` lines. Notes and reports written
    with a here-document are in neither, so a note that quotes a training command is not training."""
    code = []
    for match in HEREDOC.finditer(action):
        if CODE_HEREDOC.search(match["head"]):
            code.append(match["body"])
    commands = HEREDOC.sub(lambda m: m["head"], action)
    code.extend(INLINE_CODE.findall(commands))
    return commands, "\n".join(code)


def classify(result: dict) -> str:
    """`spoiled` applies only to episodes without a build stamp (`harness`): those ran before the metering fix
    (`0f20fbcb`), when SDK retries of a failed create used up the training runs. Later, all 8 runs can be a choice."""
    used = (result.get("usage") or {}).get("used") or {}
    if (
        "harness" not in result
        and used.get("training_runs", 0) >= 8
        and used.get("optim_steps", 0) < SPOILED_MAX_STEPS
    ):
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
    """Turns that write, edit or run training code, submit, or end the episode. Training calls count only in code the
    turn writes to a file or runs (`split_action`), not in a docs grep or a note. A .py or .sh file counts as training
    code once a turn writes it with training calls in it, and so does a copy of it; later turns that run or edit it,
    or name it in code they run, count too."""
    training_files: set[str] = set()
    turns = set()
    for row in rows:
        commands, code = split_action(_action(row))
        written = {Path(f).name for f in WRITES_FILE.findall(commands)}
        for source, copy in COPIES.findall(commands):
            if Path(source).name in training_files:
                training_files.add(Path(copy).name)
        if TRAINING_CODE.search(code):
            training_files |= written
            turns.add(row["turn"])
        elif {Path(f).name for f in RUNS_OR_EDITS.findall(f"{commands}\n{code}")} & training_files or any(
            name in code for name in training_files
        ):
            turns.add(row["turn"])
        if SUBMIT.search(commands) or SUBMIT_MARKER in commands:
            turns.add(row["turn"])
    return turns


def episode_set(episode: Path) -> tuple[str, list[dict], Counter]:
    """(class, kept rows, rows dropped by reason) for one episode folder."""
    result = json.loads((episode / "result.json").read_text())
    kind = classify(result)
    dropped_rows: Counter = Counter()
    if kind not in ("pass", "collapse"):
        return kind, [], dropped_rows
    rows = episode_rows(episode)
    dropped = training_turns(rows) if kind == "collapse" else set()
    kept = []
    for row in rows:
        if row["error"] or row["turn"] in dropped:
            continue
        reply = uniform(row["completion"][0])
        content, closed = close_fence(reply["content"])
        content, rewrites = first_person(content)
        reasoning, more = first_person(reply["reasoning_content"])
        reply = {**reply, "content": content, "reasoning_content": reasoning}
        # Earlier turns' reasoning is blank: Lightning's template renders it as an empty <think></think> anyway, so the
        # rows hold exactly what the model is shown (and no earlier self-reference by name).
        # Earlier replies get the same first-person rewrite as when they were trained, so every row agrees on them.
        history = [
            {
                **m,
                "reasoning_content": "",
                "content": first_person(m["content"])[0] if m["role"] == "assistant" else m["content"],
            }
            for m in map(uniform, row["prompt"])
        ]
        messages = [*history, reply]
        messages = [{k: eval_arm_ids(v) for k, v in m.items()} for m in messages]
        if any(REDACTED in m["content"] for m in messages):
            continue
        if NAMES_TEACHER.search(reply["content"] + reply["reasoning_content"]):
            dropped_rows["names_teacher"] += 1
            continue
        kept.append(
            {
                "messages": messages,
                "episode": row["episode"],
                "setting": result.get("setting"),
                "turn": row["turn"],
                "tier": kind,
                "fence_closed": closed,
                "identity_rewrites": rewrites + more,
            }
        )
    return kind, kept, dropped_rows


def batch_name(results: Path) -> str:
    """`episodes/teach3/results` -> `teach3`; a folder not named `results` names its own batch."""
    return results.parent.name if results.name == "results" else results.name


def in_test(episode_id: str, fraction: float) -> bool:
    """Whole episodes go to the test split, chosen by a hash of their id: rows of one episode share their prefix, so
    a split by row would put the same context on both sides."""
    return int(hashlib.sha256(episode_id.encode()).hexdigest()[:8], 16) / 2**32 < fraction


def token_counter(name: str) -> Callable[[list[dict]], int]:
    """Tokens of a row's messages rendered with `name`'s chat template, as the trainer renders them."""
    tokenizer = AutoTokenizer.from_pretrained(name)

    def count(messages: list[dict]) -> int:
        text = tokenizer.apply_chat_template(messages, tokenize=False)
        return len(tokenizer(text, add_special_tokens=False).input_ids)

    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("results", type=Path, nargs="+", help="results folders of one or more batches")
    parser.add_argument("--test-fraction", type=float, default=0.05, help="share of episodes held out as `test`")
    parser.add_argument("--tokenizer", default=None, help="with --max-length: drop rows longer than that")
    parser.add_argument("--max-length", type=int, default=None, help="the training config's max_length")
    args = parser.parse_args()
    if (args.tokenizer is None) != (args.max_length is None):
        parser.error("--tokenizer and --max-length go together")
    count = token_counter(args.tokenizer) if args.tokenizer else None
    args.out.mkdir(parents=True, exist_ok=True)
    episodes, rows, by_setting = Counter(), Counter(), Counter()
    files = {split: (args.out / f"{split}.jsonl").open("w") for split in ("train", "test")}
    for results in args.results:
        batch = batch_name(results)
        for episode in sorted(p for p in results.iterdir() if (p / "result.json").exists()):
            kind, kept, dropped_rows = episode_set(episode)
            rows.update({f"dropped_{reason}": n for reason, n in dropped_rows.items()})
            episodes[f"{batch}/{kind}"] += 1
            # "" for episodes without a build stamp (teach1): a null first in the file would type the column null for
            # the JSON loader, which then refuses the later batches' commits.
            build = (json.loads((episode / "result.json").read_text()).get("harness") or {}).get("build") or ""
            split = "test" if in_test(episode.name, args.test_fraction) else "train"
            for row in kept:
                if count is not None and count(row["messages"]) > args.max_length:
                    rows["dropped_too_long"] += 1
                    continue
                files[split].write(json.dumps({**row, "batch": batch, "build": build}) + "\n")
                rows[f"{split}/{row['tier']}"] += 1
                rows["identity_rewrites"] += row["identity_rewrites"]
                by_setting[f"{row['tier']}/{row['setting']}"] += 1
    for f in files.values():
        f.close()
    summary = {"episodes": dict(sorted(episodes.items())), "rows": dict(rows), "rows_by_setting": dict(by_setting)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))  # noqa: T201


if __name__ == "__main__":
    main()
