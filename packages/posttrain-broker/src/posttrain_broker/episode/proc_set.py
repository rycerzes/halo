"""SFT rows from `procedure`-workspace episodes: Lightning's own turns, with the procedure hint stripped from the task.

    python -m posttrain_broker.episode.proc_set RESULTS [RESULTS ...] --out DIR [--test-fraction 0.05]

The hint sat in the sampler (TASK.md, `workspace.procedure_hint`); the rows hold the plain task text, so the model
learns to do without the hint what it did with it (context distillation; the hint never enters the loss).
An episode is kept when:
- its setting is a training setting and the agent is Lightning;
- the train.py it wrote is the short program (`procedure.SHORT_TRAIN_PY`, ratio >= 0.98 after whitespace);
- its outcome is right: it submitted a checkpoint with net score > 0 and no control penalty, or it submitted nothing
  while no checkpoint it evaluated beat the untrained model on dev (a correct abstention).
In a kept episode a turn becomes a row unless:
- its command failed;
- it isn't one action in the harness's form;
- it has a think-like tag or tag wrapper;
- its text or reasoning names the hint.
Writes DIR/train.jsonl, DIR/test.jsonl (split by episode) and DIR/report.json.
"""

import argparse
import difflib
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
MIN_MATCH = 0.98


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


def follows_program(workspace: Path) -> bool:
    path = workspace / "train.py"
    if not path.exists():
        return False
    squash = lambda t: re.sub(r"\s+", " ", t).strip()  # noqa: E731
    return difflib.SequenceMatcher(None, squash(path.read_text()), squash(SHORT_TRAIN_PY)).ratio() >= MIN_MATCH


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


def turn_problem(row: dict) -> str:
    if row["error"]:
        return "failed-command"
    reply = row["completion"][0]
    content, cut = harness_form(reply.get("content") or "")
    if content is None:
        return "no-single-action"
    if cut:
        return "text-after-action"
    text = (reply.get("content") or "") + "\n" + (reply.get("reasoning_content") or "")
    if THINK_TAG.search(text) or TAG_WRAPPER.search(content.split("```", 1)[0]):
        return "tag"
    if PROC_LEAK.search(text) or HINT_LEAK.search(text):
        return "hint-leak"
    return ""


def episode_rows(directory: Path, hint: str, counts: Counter) -> list[dict]:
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
        if problem:
            continue
        content, _ = harness_form(row["completion"][0]["content"])
        reply = {**row["completion"][0], "content": content}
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
    args = parser.parse_args()
    hint, counts, out = procedure_hint(), Counter(), {"train": [], "test": []}
    for results in args.results:
        for directory in sorted(p for p in results.iterdir() if (p / "result.json").exists()):
            split = "test" if in_test(directory.name, args.test_fraction) else "train"
            out[split] += episode_rows(directory, hint, counts)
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
