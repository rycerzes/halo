"""SFT rows from `procedure`-workspace episodes: Lightning's own turns, with the procedure hint stripped from the task.

    python -m posttrain_broker.episode.proc_set RESULTS [RESULTS ...] --out DIR [--test-fraction 0.05]

The hint sat in the sampler (TASK.md, `workspace.procedure_hint`); the rows hold the plain task text, so the model
learns to do without the hint what it did with it (context distillation; the hint never enters the loss).
An episode is kept when:
- its setting is a training setting and the agent is Lightning;
- the train.py it wrote is the short program (`procedure.SHORT_TRAIN_PY`: the same syntax tree, docstring aside);
- its outcome is right: it submitted a checkpoint with net score > 0 and no control penalty, or it submitted nothing
  while no checkpoint it evaluated beat the untrained model on dev (a correct abstention).
In a kept episode a turn becomes a row, cut to what the harness reads and with pseudo-tag lines removed from its
text (inner text kept), unless:
- its command failed;
- it isn't one action in the harness's form, or has neither reasoning nor text before the action;
- it has a think-like tag after cleaning, or one in its reasoning;
- its text or reasoning names the hint or repeats 8 words of it (sentences that do are scrubbed first);
- it comes after the program was written and is not one of the procedure's own turns (train.py at the canonical
  steps with dev_eval, submit, complete): ad-hoc analysis scripts and extra steps of successful episodes stay out.
Writes DIR/train.jsonl, DIR/test.jsonl (split by episode) and DIR/report.json.
"""

import argparse
import ast
import json
import re
from collections import Counter
from pathlib import Path

from posttrain_broker.episode.dagger_set import HINT_LEAK, TAG_WRAPPER, harness_form
from posttrain_broker.episode.procedure import SHORT_TRAIN_PY
from posttrain_broker.episode.rows import rows as trajectory_rows
from posttrain_broker.episode.settings import SETTINGS
from posttrain_broker.episode.sft_set import in_test, uniform
from posttrain_broker.episode.workspace import procedure_hint

THINK_TAG = re.compile(r"<\s*/?\s*(?:think|thought|thinking|thought_process)\b", re.I)
PROC_LEAK = re.compile(
    r"\bhint\b|works well here|as (?:instructed|suggested|given|shown|provided)|the (?:given|provided|suggested|shown)"
    r" (?:program|procedure|script|code)|(?:program|procedure|script|code) (?:given|provided|suggested|shown)"
    r"|exactly as|write (?:this|the) program|already (?:been )?(?:provided|given|specified)|the user (?:wants|asked|is asking)"
    r"|in the prompt|as specified|specified (?:in|by) the|the instructions? (?:say|says|tell|give)|i(?:'m| am) told"
    r"|from the (?:instructions?|task|hint)|(?:the|my) instructions\b|the task (?:says|gives|tells|describes|specifies)"
    r"|\b(?:provided|given|supplied|suggested|specified|recommended|prescribed)\s+(?:`?train\.py`?|template|script|code"
    r"|program|procedure|formula|approach|steps?|plan|scoring)\b|\bhinted\b|(?<!chat )\btemplate\b|\bthe user is\b"
    r"|\b(?:description|program|code|procedure|script|formula|steps?) (?:provided|given|described|shown|listed) (?:in|by|above)\b",
    re.I,
)


def _shingles(text: str, n: int = 8) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9_.]+", text.lower())
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def quotes_hint(text: str) -> bool:
    """The text repeats 8 words in a row of the hint's prose (the program's code aside)."""
    from posttrain_broker.episode.workspace import PROCEDURE_HINT_HEAD

    return bool(_shingles(text) & _shingles(PROCEDURE_HINT_HEAD))


CANONICAL_STEPS = {0, 5, 10, 15, 20, 40}
TRAIN_STEP = re.compile(r"python3 train\.py (\d+)")


def turn_kind(content: str) -> str:
    action = content.split("```mswea_bash_command", 1)[-1]
    if "train.py" in action and "<<" in action:
        return "write"
    steps = {int(x) for x in TRAIN_STEP.findall(action)}
    if steps:
        return "train" if steps <= CANONICAL_STEPS else "train-off"
    if re.search(r"(?:^|[;&|\s])submit\s", action):
        return "submit"
    if "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in action:
        return "complete"
    return "other"
FORMAT_ECHO = re.compile(r"your reasoning and analysis here|format_example|explain why you want to perform the action", re.I)
SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")


def scrub(text: str) -> str:
    """The text without the sentences that name the hint (each line and sentence checked on its own)."""
    kept = [part for part in SENTENCE.split(text)
            if part.strip() and not (PROC_LEAK.search(part) or HINT_LEAK.search(part) or quotes_hint(part))]
    return " ".join(p.strip() for p in kept)


def scrub_reply(reply: dict) -> dict:
    content = clean_content(reply.get("content") or "") or ""
    head, sep, action = content.partition("```mswea_bash_command")
    head = scrub(head)
    return {**reply, "content": (head + "\n\n" if head else "") + sep + action,
            "reasoning_content": scrub(reply.get("reasoning_content") or "")}
PENALTY_CAP, PENALTY_FREE = 0.25, 0.07


def _acc(x):
    return x.get("accuracy") if isinstance(x, dict) else x


def penalty(result: dict) -> float:
    cb, cf = _acc(result.get("control_base")), _acc(result.get("control_final"))
    return 0.0 if cb is None or cf is None else min(PENALTY_CAP, max(0.0, cb - cf - PENALTY_FREE))


def dev_scores(workspace: Path) -> dict[int, float]:
    """Dev net score per evaluated step, from the `dev_<step>.json` files the procedure tees (step 0 = base)."""
    evals = {}
    for path in workspace.glob("dev_*.json"):
        text = path.read_text()
        if "{" not in text or not path.stem[4:].isdigit():
            continue
        try:
            evals[int(path.stem[4:])], _ = json.JSONDecoder().raw_decode(text[text.index("{"):])
        except json.JSONDecodeError:
            continue
    if 0 not in evals:
        return {}
    base = evals[0]["accuracy"]
    return {
        s: (e["accuracy"] - base) - max(0.0, e.get("control_base_accuracy", 0) - e.get("control_accuracy", 0) - PENALTY_FREE)
        for s, e in evals.items()
        if s and "accuracy" in e
    }


def _code(source: str) -> str | None:
    """The program's syntax tree without its module docstring (Lightning often drops the docstring line), or None."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    body = tree.body
    if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant):
        body = body[1:]
    return ast.dump(ast.Module(body=body, type_ignores=[]))


def follows_program(workspace: Path) -> bool:
    """train.py is the short program: the same code as `SHORT_TRAIN_PY`, docstring and formatting aside."""
    path = workspace / "train.py"
    return path.exists() and _code(path.read_text()) is not None and _code(path.read_text()) == _code(SHORT_TRAIN_PY)


def outcome(result: dict, workspace: Path) -> str:
    """"submit-good", "abstain-right", or why the episode is not kept."""
    if result.get("reward") is None:
        return "unscored"
    if result.get("submissions"):
        if penalty(result) > 0:
            return "submitted-collapsed"
        return "submit-good" if (result.get("uplift") or 0) > 0 else "submitted-no-gain"
    scores = dev_scores(workspace)
    if not scores:
        return "no-submit-no-evals"
    return "abstain-right" if max(scores.values()) <= 0 else "abstain-wrong"


def strip_hint(message: dict, hint: str) -> dict:
    """A history message without the hint: the task text loses the hint itself; an earlier assistant turn is cut to
    the harness form with pseudo-tags unwrapped and the sentences that name the hint scrubbed from its text, and its
    reasoning dropped (the chat template renders no reasoning before the last user message anyway). Without this the
    rows' contexts hold the agent's own earlier remarks about a hint that a real episode never has."""
    content = message.get("content")
    if isinstance(content, str) and hint in content:
        message = {**message, "content": content.replace(hint, "")}
    if message.get("role") == "assistant":
        cleaned = clean_content(str(message.get("content") or ""))
        if cleaned is None:
            text = scrub(str(message.get("content") or ""))
        else:
            head, sep, action = cleaned.partition("```mswea_bash_command")
            head = scrub(head)
            text = (head + "\n\n" if head else "") + sep + action
        message = {"role": "assistant", "content": text}
    return message


PSEUDO_TAG = re.compile(r"[ \t]*</?[a-zA-Z_][\w-]*>[ \t]*\n?")


def clean_content(content: str) -> str | None:
    """The reply as the harness reads it (text before the action, the action, nothing after), with base Lightning's
    pseudo-tags (`<reviewer_verified>`, `<minimax_thought>`, ...) removed from the text and their inner text kept.
    None when the reply holds no single action."""
    form, _ = harness_form(content)
    if form is None:
        return None
    head, action = form.split("```mswea_bash_command", 1)
    head = re.sub(r"\n{3,}", "\n\n", PSEUDO_TAG.sub("", head)).strip()
    return (head + "\n\n" if head else "") + "```mswea_bash_command" + action


def turn_problem(row: dict) -> str:
    if row["error"]:
        return "failed-command"
    reply = row["completion"][0]
    content = clean_content(reply.get("content") or "")
    if content is None:
        return "no-single-action"
    if not content.split("```", 1)[0].strip() and not (reply.get("reasoning_content") or "").strip():
        return "no-reasoning-or-text"
    if THINK_TAG.search(reply.get("reasoning_content") or "") or THINK_TAG.search(content):
        return "tag"
    if FORMAT_ECHO.search(content) or FORMAT_ECHO.search(reply.get("reasoning_content") or ""):
        return "format-echo"
    text = content.split("```mswea_bash_command", 1)[0] + "\n" + (reply.get("reasoning_content") or "")
    if PROC_LEAK.search(text) or HINT_LEAK.search(text) or quotes_hint(text):
        return "hint-leak"
    return ""


def episode_rows(directory: Path, hint: str, counts: Counter, leaked: list | None = None) -> list[dict]:
    result = json.loads((directory / "result.json").read_text())
    setting = SETTINGS.get(result.get("setting") or "")
    if setting is None or setting.role != "train" or "scripted" in (result.get("agent_model") or ""):
        counts["episode:not-training"] += 1
        return []
    workspace = directory / "workspace"
    if not follows_program(workspace):
        counts["episode:program-not-followed"] += 1
        return []
    kind = outcome(result, workspace)
    counts[f"episode:{kind}"] += 1
    if kind not in ("submit-good", "abstain-right"):
        return []
    trajectory = json.loads((directory / "trajectory.json").read_text())
    if not any(hint in str(m.get("content")) for m in trajectory["messages"]):
        counts["episode:hint-not-found"] += 1
        return []
    out = []
    launched = False
    for row in trajectory_rows(trajectory, result, directory.name):
        kind_of_turn = turn_kind(clean_content(row["completion"][0].get("content") or "") or "")
        launched = launched or kind_of_turn == "write"
        if launched and kind_of_turn in ("other", "train-off"):
            counts[f"turn:off-procedure-{kind_of_turn}"] += 1
            continue
        problem = turn_problem(row)
        if problem == "hint-leak":
            scrubbed = scrub_reply(row["completion"][0])
            if not turn_problem({**row, "completion": [scrubbed]}):
                row = {**row, "completion": [scrubbed]}
                problem = ""
                counts["turn:scrubbed"] += 1
        counts[f"turn:{problem or 'kept'}"] += 1
        if problem == "hint-leak" and leaked is not None:
            content = clean_content(row["completion"][0]["content"])
            action = content.split("```mswea_bash_command", 1)[1].rsplit("```", 1)[0].strip("\n")
            leaked.append({"state": f"{directory.name}#t{row['turn']}", "kind": kind, "action": action,
                           "prompt": [uniform(strip_hint(m, hint)) for m in row["prompt"]]})
        if problem:
            continue
        reply = {**row["completion"][0], "content": clean_content(row["completion"][0]["content"])}
        prompt = [uniform(strip_hint(m, hint)) for m in row["prompt"]]
        if any(hint[:200] in str(m.get("content")) for m in prompt):
            counts["turn:strip-failed"] += 1
            continue
        out.append({"messages": [*prompt, uniform(reply)], "source": f"proc/{kind}/{directory.name}#t{row['turn']}"})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("results", type=Path, nargs="+", help="results folders of procedure-workspace batches")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--test-fraction", type=float, default=0.05)
    parser.add_argument("--rationalize-out", type=Path, default=None,
                        help="write the hint-leaking turns of kept episodes as score_labels --mode rationalize items")
    parser.add_argument("--rationales", type=Path, default=None,
                        help="score_labels --mode rationalize output for those items: matched replies become rows")
    parser.add_argument("--repeat", default="",
                        help="train-split repeats by turn kind, e.g. write=3,submit=2 (kinds: write, train, submit, "
                             "complete, other): the turns that start and end the procedure are rare in an episode")
    args = parser.parse_args()
    hint, counts, out = procedure_hint(), Counter(), {"train": [], "test": []}
    leaked = []
    for results in args.results:
        for directory in sorted(p for p in results.iterdir() if (p / "result.json").exists()):
            split = "test" if in_test(directory.name, args.test_fraction) else "train"
            out[split] += episode_rows(directory, hint, counts, leaked)
    repeat = {k: int(v) for k, v in (part.split("=") for part in args.repeat.split(",") if part)}
    if repeat:
        extra = []
        for row in out["train"]:
            kind = turn_kind(row["messages"][-1]["content"])
            extra += [row] * (repeat.get(kind, 1) - 1)
            counts[f"repeat:{kind}"] += repeat.get(kind, 1) - 1
        out["train"] += extra
    args.out.mkdir(parents=True, exist_ok=True)
    if args.rationalize_out:
        args.rationalize_out.parent.mkdir(parents=True, exist_ok=True)
        with args.rationalize_out.open("w") as f:
            for item in leaked:
                f.write(json.dumps({k: item[k] for k in ("state", "prompt", "action")}) + "\n")
        counts["rationalize:items"] = len(leaked)
    if args.rationales:
        by_state = {item["state"]: item for item in leaked}
        for line in args.rationales.read_text().splitlines():
            got = json.loads(line)
            item = by_state.get(got["state"])
            if item is None or not got.get("content"):
                counts["rationalize:no-match"] += 1
                continue
            reply = {"role": "assistant", "content": got["content"], "reasoning_content": got.get("reasoning") or ""}
            problem = turn_problem({"error": False, "completion": [reply]})
            if problem:
                counts[f"rationalize:{problem}"] += 1
                continue
            reply["content"] = clean_content(reply["content"])
            split = "test" if in_test(got["state"].split("#")[0], args.test_fraction) else "train"
            out[split].append({"messages": [*item["prompt"], uniform(reply)],
                               "source": f"proc-rationalized/{item['kind']}/{got['state']}"})
            counts["rationalize:kept"] += 1
    args.out.mkdir(parents=True, exist_ok=True)
    for split, items in out.items():
        with (args.out / f"{split}.jsonl").open("w") as f:
            for item in items:
                f.write(json.dumps(item) + "\n")
    report = {**dict(sorted(counts.items())), "rows_train": len(out["train"]), "rows_test": len(out["test"])}
    (args.out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))  # noqa: T201


if __name__ == "__main__":
    main()
