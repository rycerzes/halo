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
- its text or reasoning names the hint.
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
    r"|exactly as|write (?:this|the) program|already (?:been )?(?:provided|given|specified)|the user (?:wants|asked|is asking)",
    re.I,
)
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
    content = message.get("content")
    if isinstance(content, str) and hint in content:
        return {**message, "content": content.replace(hint, "")}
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
    text = content + "\n" + (reply.get("reasoning_content") or "")
    if PROC_LEAK.search(text) or HINT_LEAK.search(text):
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
    for row in trajectory_rows(trajectory, result, directory.name):
        problem = turn_problem(row)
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
    args = parser.parse_args()
    hint, counts, out = procedure_hint(), Counter(), {"train": [], "test": []}
    leaked = []
    for results in args.results:
        for directory in sorted(p for p in results.iterdir() if (p / "result.json").exists()):
            split = "test" if in_test(directory.name, args.test_fraction) else "train"
            out[split] += episode_rows(directory, hint, counts, leaked)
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
