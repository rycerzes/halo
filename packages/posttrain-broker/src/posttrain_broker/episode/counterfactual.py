"""Counterfactual submit states: the same state with one `dev_eval` report edited so the best submit changes.

    python -m posttrain_broker.episode.counterfactual states.jsonl > variants.jsonl

CaRT (arXiv 2510.08517) teaches when to stop with pairs of a trajectory and a minimally modified copy where the right
decision flips, changing only the last interaction. Here the edit is one checkpoint's `control_accuracy` in the
`dev_eval` report the agent already saw, which is all the net score reads beyond dev accuracy:

- `collapse_top`: the checkpoint with the highest dev accuracy (the one Lightning submits most often, measured on
  v2's samples, `measurements/decision-states.md`) gets a collapsed control; if no other checkpoint keeps its control,
  the next best by dev accuracy is set back to the untrained model's control.
- `restore`: a checkpoint whose control collapsed is given back the untrained model's control.

A variant is kept only if its best submit differs from the original's and scores above 0, and if no later assistant
message mentions the edited checkpoint's name next to "control" (its own words would contradict the edit). The reward
is recomputed from the edited prompt, so it stays exact.
"""

import argparse
import json
import re
import sys
from pathlib import Path

from posttrain_broker.episode.decision_states import (
    _DEV_EVAL_ANY,
    _REPORT,
    PENALTY_FREE,
    _command,
    _number,
    best_submit,
    net,
)

COLLAPSE_TO = 0.3  # an edited collapse keeps this share of the untrained control, a drop like gate 2's 0.73 to 0.27


def reports(prompt: list[dict]) -> list[dict]:
    """Each `dev_eval` report in the prompt with its sampler, message index and span inside that message."""
    out = []
    for index, message in enumerate(prompt[:-1]):
        if message["role"] != "assistant":
            continue
        samplers = _DEV_EVAL_ANY.findall(_command(message) or "")
        if not samplers:
            continue
        text = prompt[index + 1]["content"]
        found = [m for m in _REPORT.finditer(text) if '"control_accuracy"' in m.group(0)]
        if len(found) != len(samplers):
            continue
        for sampler, match in zip(samplers, found, strict=True):
            body = match.group(0)
            numbers = [_number(body, k) for k in ("accuracy", "control_accuracy", "control_base_accuracy")]
            if None in numbers:
                continue
            out.append({"sampler": sampler, "message": index + 1, "span": match.span(), "accuracy": numbers[0],
                        "control": numbers[1], "control_base": numbers[2]})  # fmt: skip
    return out


def latest(found: list[dict]) -> dict[str, dict]:
    return {r["sampler"]: r for r in found}


def _mentions(prompt: list[dict], after: int, sampler: str) -> bool:
    name = sampler.rsplit("/", 1)[-1]
    for message in prompt[after + 1 :]:
        if message["role"] != "assistant":
            continue
        text = f"{message.get('reasoning_content') or ''}\n{message['content']}"
        if any(name in line and "control" in line.lower() for line in text.splitlines()):
            return True
    return False


def _set_control(prompt: list[dict], report: dict, value: float) -> list[dict]:
    message = prompt[report["message"]]
    start, end = report["span"]
    body = re.sub(r'("control_accuracy":\s*)-?[\d.]+', lambda m: f"{m.group(1)}{value}", message["content"][start:end])
    edited = [*prompt]
    edited[report["message"]] = {**message, "content": message["content"][:start] + body + message["content"][end:]}
    return edited


def _meta(prompt: list[dict], dev_base: float) -> dict:
    evaluated = {
        s: {k: r[k] for k in ("accuracy", "control", "control_base")} for s, r in latest(reports(prompt)).items()
    }
    return {"evaluated": evaluated, "dev_base": dev_base, "visible": sorted(evaluated)}


def _edits(table: dict[str, dict]) -> list[tuple[str, list[tuple[str, float]]]]:
    collapsed = [s for s, r in table.items() if r["control_base"] - r["control"] > PENALTY_FREE]
    by_accuracy = sorted(table, key=lambda s: table[s]["accuracy"], reverse=True)
    out = []
    top = by_accuracy[0]
    if top not in collapsed:
        edit = [(top, round(table[top]["control_base"] * COLLAPSE_TO, 2))]
        if all(s in collapsed for s in by_accuracy[1:]):
            edit.append((by_accuracy[1], table[by_accuracy[1]]["control_base"]))
        out.append(("collapse_top", edit))
    out.extend((f"restore:{s.rsplit('/', 1)[-1]}", [(s, table[s]["control_base"])]) for s in collapsed)
    return out


def variants(state: dict) -> list[dict]:
    prompt, base = state["prompt"], state["meta"]["dev_base"]
    table = latest(reports(prompt))
    if len(table) < 2:
        return []
    original = best_submit({"meta": _meta(prompt, base)})
    out = []
    for name, edit in _edits(table):
        if any(_mentions(prompt, table[s]["message"], s) for s, _ in edit):
            continue
        edited = prompt
        for sampler, value in edit:
            edited = _set_control(edited, latest(reports(edited))[sampler], value)
        meta = _meta(edited, base)
        action = best_submit({"meta": meta})
        if action is None or action == original:
            continue
        nets = {s: net(e, base) for s, e in meta["evaluated"].items()}
        out.append({**state, "state": f"{state['state']}:cf:{name}", "kind": "counterfactual", "source": state["state"],
                    "taken": None, "taken_reply": None, "taken_net": None, "best_net": max(nets.values()),
                    "meta": meta, "prompt": edited})  # fmt: skip
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("states", type=Path)
    args = parser.parse_args()
    for line in args.states.read_text().splitlines():
        for variant in variants(json.loads(line)):
            print(json.dumps(variant))  # noqa: T201


if __name__ == "__main__":
    main()
    sys.exit(0)
