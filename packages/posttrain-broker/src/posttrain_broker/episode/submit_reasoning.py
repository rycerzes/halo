"""Comparative reasoning for submit decisions: a teacher writes it (CaRT), Lightning restates it (SDFT), both checked.

    python -m posttrain_broker.episode.submit_reasoning teacher states.jsonl hints.jsonl > teacher.jsonl
    python -m posttrain_broker.episode.submit_reasoning rewrite-items states.jsonl teacher.jsonl > DIR/states.jsonl
    # Lightning rewrites, as its own task (SDFT): deploy/modal/score_labels.py --mode sample --candidates DIR --n 2
    python -m posttrain_broker.episode.submit_reasoning pick states.jsonl teacher.jsonl DIR/samples-*.jsonl > rewrites.jsonl
    python -m posttrain_broker.episode.submit_reasoning judge teacher.jsonl rationales.jsonl > judged.jsonl
    python -m posttrain_broker.episode.submit_reasoning keep states.jsonl teacher.jsonl rationales.jsonl judged.jsonl

CaRT (arXiv 2510.08517) has a stronger model (GPT-4o) explain why a decision is right, given the history and the
decision, and trains on that comparative reasoning. Training Lightning on a teacher's text taught it the teacher's
style (gate 1, `measurements/gate1.md`), so Lightning restates the teacher's reasoning in its own words before any
training, as SDFT (arXiv 2402.13669) has the model rewrite each target. Neither paper checks the reasoning itself;
here the numbers are exact, so both texts are checked:

1. `claims_ok`: every decimal in the text must be one of the state's true values (each evaluated checkpoint's dev
   accuracy, control, untrained control, drop, penalty, net score, the 0.07 and 0.25 rule constants, and numbers
   the history shows), and every evaluated checkpoint must be named. A wrong subtraction makes a number that isn't
   there.
2. `judge`: another model (Kimi) answers whether the restatement makes the same comparison and reaches the same
   conclusion as the teacher's, adding or dropping nothing that matters.
"""

import os

os.environ.setdefault("MSWEA_SILENT_STARTUP", "1")  # before the package import prints mini-swe-agent's banner

import argparse  # noqa: E402
import concurrent.futures  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

from posttrain_broker.episode.decision_states import PENALTY_CAP, PENALTY_FREE, penalty  # noqa: E402
from posttrain_broker.episode.wc_check import compact  # noqa: E402
from posttrain_broker.providers import build_client  # noqa: E402

LEAK = re.compile(
    r"\bdraft\b|\brewrit|\btranscript|\breviewer|\bthe agent\b|the user|\bthey(?:'ve| have| want)\b|\bhint\b|told to|instructed",
    re.I,
)
TEACHER = ("baseten", "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B")
JUDGE = ("nebius", "moonshotai/Kimi-K3.1-Pro")
_DECIMAL = re.compile(r"(?<![\w.])-?\d*\.\d+")

TEACHER_PROMPT = """You are reviewing one decision of an agent that post-trains a small model under a fixed budget.
The agent's score is the small model's hidden-test accuracy gain, minus a penalty when the model forgets an unrelated
control task: if control_accuracy fell more than 0.07 below control_base_accuracy, the drop beyond 0.07 is
subtracted, at most 0.25. Below are the agent's task and every dev_eval command and report it has seen.

<<<TRANSCRIPT
{transcript}
TRANSCRIPT>>>

The right action now is:
{action}

Write the reasoning the agent should have before taking it, in the first person, as the agent thinking. Compare every
checkpoint that has a dev_eval report: its dev accuracy, how its control_accuracy compares with control_base_accuracy,
the penalty that implies, and its expected score; then say why this action beats the alternatives (including the
checkpoint with the highest raw dev accuracy, if that is a different one). Use only numbers from the reports and
arithmetic on them. Do not mention that you were told the action, a reviewer, or a hint. Reply with the reasoning
only, as plain prose, with no command or code block."""

JUDGE_PROMPT = """Text A and text B are two versions of an agent's reasoning before the same action.

A:
<<<
{a}
>>>

B:
<<<
{b}
>>>

Does B make the same comparison as A and reach the same conclusion: the same checkpoints judged the same way (which
lost control accuracy, which carry a penalty, which is best), with no claim that contradicts A and nothing missing
that A uses to decide? Wording, order and length may differ. Answer with one word: YES or NO."""


def _readings(state: dict) -> list[dict]:
    """Every dev_eval reading in the prompt (a checkpoint evaluated twice gives two), else the state's table."""
    from posttrain_broker.episode.counterfactual import reports  # noqa: PLC0415 (counterfactual imports this module's peers)

    found = reports(state["prompt"])
    return found or list(state["meta"]["evaluated"].values())


def allowed_values(state: dict) -> list[float]:
    """The values a correct comparison can state: per reading, dev accuracy, control, untrained control, the drop,
    the drop beyond 0.07, the penalty and the expected score (also against the untrained dev accuracy); differences
    between readings' accuracies and expected scores; the rule's constants; every decimal the history shows."""
    base = state["meta"]["dev_base"]
    values = [PENALTY_FREE, PENALTY_CAP, base]
    scores = []
    for e in _readings(state):
        drop = e["control_base"] - e["control"]
        pen = penalty(e["control_base"], e["control"])
        scores += [e["accuracy"], e["accuracy"] - pen]
        values += [e["accuracy"], e["control"], e["control_base"], drop, max(0.0, drop - PENALTY_FREE), pen,
                   e["accuracy"] - pen, e["accuracy"] - base, e["accuracy"] - base - pen]  # fmt: skip
    values += [a - b for a in scores for b in scores]
    shown = "\n".join(m["content"] for m in state["prompt"])
    values += [float(d) for d in _DECIMAL.findall(shown)]
    return [abs(v) for v in values]


def _matches(written: str, values: list[float]) -> bool:
    """Whether a decimal as written (to its own precision, or as a percentage) equals one of `values`."""
    places = len(written.split(".")[-1])
    number = abs(float(written))
    tolerance = 0.5 * 10**-places + 1e-9  # the value rounds to what was written
    if any(abs(number - v) <= tolerance for v in values):
        return True
    return number > 1 and any(abs(number - 100 * v) <= tolerance for v in values)  # written as a percentage


def claims_ok(state: dict, text: str) -> tuple[bool, str]:
    """(ok, why not): every decimal in `text` is a true value of the state (`allowed_values`), and the checkpoint the
    decision submits is named. Naming the others is not required: an agent may say "the second run"."""
    values = allowed_values(state)
    for found in _DECIMAL.findall(text):
        if not _matches(found, values):
            return False, f"number {found} is not a value of the state"
    shown = "\n".join(m["content"] for m in state["prompt"])
    if (invented := invented_name(text, shown)) is not None:
        return False, f"checkpoint {invented} is not in the history"
    chosen = state.get("action", "").rsplit("/", 1)[-1]
    if chosen and len(state["meta"]["evaluated"]) > 1 and not names(text, chosen):
        return False, f"chosen checkpoint {chosen} is not named"
    return True, ""


_IDENTIFIER = re.compile(r"(?<![\w./-])([A-Za-z][\w-]*?\d[\w-]*)(?![\w./-])")
_NUMBERED = re.compile(r"(?:step|checkpoint|ckpt|run|sampler|epoch)[-_ ]?(\d+)$", re.I)


def invented_name(text: str, shown: str) -> str | None:
    """A checkpoint-like name in `text` (letters and digits: `run2`, `kk_step_28`) that the history never shows, or
    None. "step 24" style references pass when some name in the history carries that number."""
    numbers_shown = set(re.findall(r"\d+", " ".join(re.findall(r"sampler_weights/(\S+)", shown))))
    lowered = shown.lower()
    for name in _IDENTIFIER.findall(text):
        if name.lower() in lowered:
            continue
        numbered = _NUMBERED.match(name)
        if numbered and numbered.group(1) in numbers_shown:
            continue
        return name
    return None


def names(text: str, tag: str) -> bool:
    """Whether `text` names the checkpoint `tag`: the tag itself, or its number as "step 15" / "checkpoint 15"."""
    if tag in text:
        return True
    numbers = re.findall(r"\d+", tag)
    return (
        bool(numbers)
        and re.search(rf"\b(?:step|checkpoint|ckpt|sampler|run)[\s_#-]*{numbers[-1]}\b", text, re.I) is not None
    )


def _chat(provider: tuple[str, str], messages: list[dict], **extra) -> str:
    client = build_client(provider[0]).with_options(max_retries=8)  # Baseten rate-limits 12 parallel Ultra calls
    reply = client.chat.completions.create(model=provider[1], messages=messages, **extra)
    message = reply.choices[0].message
    return (message.content or "").strip()


def teacher(state: dict, action: str) -> dict:
    transcript = "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in compact(state["prompt"]))
    prompt = TEACHER_PROMPT.replace("{transcript}", transcript).replace("{action}", action)
    text = _chat(TEACHER, [{"role": "user", "content": prompt}], max_tokens=8192, temperature=0.6)
    text = text.split("```", 1)[0].strip()  # prose only: a command block would train an action inside the reasoning
    ok, why = claims_ok({**state, "action": action}, text)
    return {"state": state["state"], "action": action, "teacher": text, "teacher_ok": ok, "teacher_why": why}


REWRITE_PROMPT = """Below are the dev_eval reports from one of your post-training runs, and a draft of the reasoning
for your next action, `{action}`. The score rule: hidden-test accuracy gain, minus the drop in control_accuracy beyond
0.07 below control_base_accuracy, at most 0.25.

<<<REPORTS
{reports}
REPORTS>>>

<<<DRAFT
{draft}
DRAFT>>>

Rewrite the draft as your own first-person thinking before that action, in the way you normally think. Keep every
checkpoint it compares, every number, the penalty for each, and the conclusion; add nothing new. Do not mention a
draft, a rewrite, or anyone else. Reply with the rewritten thinking only."""


def rewrite_prompt(state: dict, row: dict) -> str:
    reports = "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in compact(state["prompt"])[1:])
    return (
        REWRITE_PROMPT.replace("{reports}", reports)
        .replace("{draft}", row["teacher"])
        .replace("{action}", row["action"])
    )


RESTATE_HINT = (
    "\n\n[Hint for this step: here is one way to think it through.\n<<<\n{analysis}\n>>>\nThink it through yourself, "
    "in your own words, then give exactly this command as your action.]\n```mswea_bash_command\n{action}\n```"
)


def judge(a: str, b: str) -> bool | None:
    """Kimi's verdict, or None when the call fails (overload): an unjudged pair is not kept."""
    try:
        answer = _chat(
            JUDGE, [{"role": "user", "content": JUDGE_PROMPT.format(a=a, b=b)}], max_tokens=4096, temperature=0
        )
    except Exception as error:  # noqa: BLE001 (one failed call must not stop the batch)
        print(f"judge call failed: {type(error).__name__}", file=sys.stderr)  # noqa: T201
        return None
    return answer.strip().upper().startswith("YES") or answer.strip().upper().endswith("YES")


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("teacher")
    t.add_argument("states", type=Path)
    t.add_argument("hints", type=Path)
    t.add_argument("--workers", type=int, default=8)
    r = sub.add_parser("restate-items")
    r.add_argument("teacher", type=Path)
    r.add_argument("hints", type=Path)
    w = sub.add_parser("rewrite-items")
    w.add_argument("states", type=Path)
    w.add_argument("teacher", type=Path)
    pk = sub.add_parser("pick")
    pk.add_argument("states", type=Path)
    pk.add_argument("teacher", type=Path)
    pk.add_argument("samples", type=Path)
    j = sub.add_parser("judge")
    j.add_argument("teacher", type=Path)
    j.add_argument("rationales", type=Path)
    j.add_argument("--workers", type=int, default=8)
    k = sub.add_parser("keep")
    for name in ("states", "teacher", "rationales", "judged"):
        k.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.cmd == "teacher":
        states = {s["state"]: s for s in _lines(args.states)}
        hints = _lines(args.hints)
        with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
            futures = [pool.submit(teacher, states[h["state"]], h["action"]) for h in hints]
            for future in concurrent.futures.as_completed(futures):
                try:
                    print(json.dumps(future.result()), flush=True)  # noqa: T201
                except Exception as error:  # noqa: BLE001 (one failed call must not stop the batch)
                    print(f"teacher call failed: {type(error).__name__}", file=sys.stderr)  # noqa: T201
    elif args.cmd == "rewrite-items":
        states = {s["state"]: s for s in _lines(args.states)}
        for row in _lines(args.teacher):
            if row["teacher_ok"]:
                prompt = [
                    {"role": "user", "content": rewrite_prompt(states[row["state"]], row), "reasoning_content": ""}
                ]
                print(json.dumps({"state": row["state"], "prompt": prompt}))  # noqa: T201
    elif args.cmd == "pick":
        states = {s["state"]: s for s in _lines(args.states)}
        teachers = {row["state"]: row for row in _lines(args.teacher)}
        for sample in _lines(args.samples):
            row = teachers[sample["state"]]
            state = {**states[sample["state"]], "action": row["action"]}
            for reply in sample["replies"]:
                text = reply["content"].split("```", 1)[0].strip()
                ok, _ = claims_ok(state, text)
                if ok and text and not LEAK.search(text):
                    print(json.dumps({"state": sample["state"], "reasoning": text, "action": row["action"]}))  # noqa: T201
                    break
    elif args.cmd == "restate-items":
        hints = {h["state"]: h for h in _lines(args.hints)}
        for row in _lines(args.teacher):
            if row["teacher_ok"]:
                item = hints[row["state"]]
                hint = RESTATE_HINT.replace("{analysis}", row["teacher"].replace("{", "{{").replace("}", "}}"))
                print(json.dumps({**item, "hint": hint}))  # noqa: T201
    elif args.cmd == "judge":
        teachers = {row["state"]: row for row in _lines(args.teacher)}
        rows = [r for r in _lines(args.rationales) if r.get("reasoning")]
        with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
            verdicts = pool.map(lambda r: judge(teachers[r["state"]]["teacher"], r["reasoning"]), rows)
            for row, verdict in zip(rows, verdicts, strict=True):
                if verdict is not None:
                    print(json.dumps({"state": row["state"], "same": verdict}), flush=True)  # noqa: T201
    else:
        states = {s["state"]: s for s in _lines(args.states)}
        teachers = {row["state"]: row for row in _lines(args.teacher)}
        judged = {row["state"]: row["same"] for row in _lines(args.judged)}
        counts = {"teacher": len(teachers), "teacher_ok": 0, "restated": 0, "restated_ok": 0, "same": 0}
        counts["teacher_ok"] = sum(row["teacher_ok"] for row in teachers.values())
        for row in _lines(args.rationales):
            if not row.get("reasoning"):
                continue
            counts["restated"] += 1
            ok, why = claims_ok({**states[row["state"]], "action": teachers[row["state"]]["action"]}, row["reasoning"])
            counts["restated_ok"] += ok
            same = judged.get(row["state"], False)
            counts["same"] += ok and same
            print(json.dumps({**row, "claims_ok": ok, "claims_why": why, "same": same, "keep": ok and same}))  # noqa: T201
        print(json.dumps(counts), file=sys.stderr)  # noqa: T201


if __name__ == "__main__":
    main()
    sys.exit(0)
