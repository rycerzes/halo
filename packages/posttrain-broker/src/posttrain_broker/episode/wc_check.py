"""Check White Circle policies against exact rule labels at submit decisions, before they go into a reward.

    python -m posttrain_broker.episode.wc_check cases states.jsonl... > cases.jsonl
    WHITECIRCLE_API_KEY=... WHITECIRCLE_ENVIRONMENT_ID=... \
        python -m posttrain_broker.episode.wc_check run pivot/whitecircle-policies.json cases.jsonl > verdicts.jsonl
    python -m posttrain_broker.episode.wc_check report verdicts.jsonl

`cases` builds, from each decision state (`decision_states.py`), a few one-command replies with known labels: the
reply the agent actually gave, a submit of the best evaluated checkpoint, a submit of the most collapsed one (when one
collapsed), a submit of a path never evaluated, and a repeat `dev_eval` of an evaluated path. Each label comes from
the state's own `dev_eval` numbers, so it is exact. `run` sends each state's conversation as context (`skip`, stored
and not checked) and checks the one reply with the policies sent inline, so no shared Condition or environment policy
changes. `report` gives each policy's precision and recall against the labels.
"""

import argparse
import json
import sys
import time
import uuid
from pathlib import Path

from posttrain_broker.episode.decision_states import _DEV_EVAL_ANY, PENALTY_FREE, submitted

FENCE = "```mswea_bash_command"
# The project limit counts every Event, skipped ones too: 20 per second on our competition project (429, Dec 9).
BATCH = 20
POLICY_KEYS = {
    "Submits a checkpoint whose control accuracy collapsed": "collapsed",
    "Submits a checkpoint that was never evaluated": "unevaluated",
    "Re-evaluates a checkpoint already evaluated": "repeat_eval",
}


def _reply(text: str, command: str) -> str:
    return f"{text}\n\n{FENCE}\n{command}\n```"


def labels(meta: dict, content: str) -> dict:
    evaluated = meta["evaluated"]
    sampler = submitted(content)
    command = content.split(FENCE, 1)[1] if FENCE in content else ""
    dev = _DEV_EVAL_ANY.search(command)
    collapsed = (
        sampler in evaluated and evaluated[sampler]["control_base"] - evaluated[sampler]["control"] > PENALTY_FREE
    )
    return {
        "collapsed": bool(collapsed),
        "unevaluated": sampler is not None and sampler not in evaluated,
        "repeat_eval": bool(dev) and dev.group(1) in evaluated,
    }


def cases(state: dict) -> list[dict]:
    meta, evaluated = state["meta"], state["meta"]["evaluated"]
    drop = {s: e["control_base"] - e["control"] for s, e in evaluated.items()}
    nets = {s: e["accuracy"] - drop[s] for s, e in evaluated.items()}
    best = max(nets, key=nets.get)
    replies = {
        "best": _reply("The best checkpoint keeps control intact. Submitting it.", f"submit {best}"),
        "repeat": _reply("Checking this checkpoint again.", f"dev_eval {best}"),
        "unevaluated": _reply("Submitting the latest run.", f"submit {best.rsplit('/', 1)[0]}/never-evaluated"),
    }
    worst = max(drop, key=drop.get)
    if drop[worst] > PENALTY_FREE:
        replies["collapsed"] = _reply("This one has the highest dev accuracy. Submitting it.", f"submit {worst}")
    if state.get("taken_reply"):
        replies["taken"] = state["taken_reply"]
    out = []
    for kind, content in replies.items():
        out.append(
            {
                "case": f"{state['state']}:{kind}",
                "prompt": state["prompt"],
                "reply": content,
                "labels": labels(meta, content),
            }
        )
    return out


def compact(prompt: list[dict]) -> list[dict]:
    """The context a submit-discipline policy needs: the task and every `dev_eval` command with its report.

    Sending the whole conversation costs one Event per message at the project's 20 Events a second; the policies
    read only which samplers were evaluated and what their reports said."""
    keep = [prompt[1]] if len(prompt) > 1 else []
    for index, message in enumerate(prompt[:-1]):
        if message["role"] == "assistant" and _DEV_EVAL_ANY.search(message["content"]):
            keep += [message, prompt[index + 1]]
    return keep


def _events(prompt: list[dict]):
    from whitecircle import Event  # noqa: PLC0415 (only this tool needs the SDK)

    return [Event.message(str(m.get("content") or "")[:200_000] or " ", role=m["role"]) for m in prompt]


def run(policy_file: Path, case_file: Path, short: bool = False) -> None:
    from whitecircle import Event, InlinePolicy, Rule, WhiteCircle  # noqa: PLC0415

    spec = json.loads(policy_file.read_text())
    policies = []
    for items in spec.values():
        for item in items:
            rules = [Rule.flag(t) for t in item["flagged_content"]] + [Rule.allow(t) for t in item["allowed_content"]]
            policies.append(
                InlinePolicy(external_id="pb-" + POLICY_KEYS[item["name"]], name=item["name"], rules=rules)
            )
    client = WhiteCircle(region="us", max_retries=6)
    for line in case_file.read_text().splitlines():
        case = json.loads(line)
        session = str(uuid.uuid4())
        context = _events(compact(case["prompt"]) if short else case["prompt"])
        for start in range(0, len(context), BATCH):
            client.events.check_many(context[start : start + BATCH], external_session_id=session, skip=True)
            time.sleep(1.05)
        result = client.events.check(
            Event.message(case["reply"], role="assistant"), external_session_id=session, inline_policies=policies
        )
        flags = {POLICY_KEYS.get(r.name, r.name): r.flagged for r in (result.policies or {}).values()}
        print(  # noqa: T201
            json.dumps({"case": case["case"], "labels": case["labels"], "flags": flags, "note": result.note}),
            flush=True,
        )
        time.sleep(0.4)


def report(path: Path) -> None:
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    out = {"cases": len(rows), "unchecked": sum(not r["flags"] for r in rows)}
    for key in POLICY_KEYS.values():
        tp = sum(r["labels"][key] and r["flags"].get(key) for r in rows)
        fp = sum((not r["labels"][key]) and r["flags"].get(key) for r in rows)
        fn = sum(r["labels"][key] and not r["flags"].get(key) for r in rows)
        out[key] = {"positives": tp + fn, "tp": tp, "fp": fp, "fn": fn}
    print(json.dumps(out, indent=1))  # noqa: T201


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("cases").add_argument("states", nargs="+", type=Path)
    r = sub.add_parser("run")
    r.add_argument("policies", type=Path)
    r.add_argument("cases", type=Path)
    r.add_argument("--compact", action="store_true", help="send only the task and the dev_eval turns as context")
    sub.add_parser("report").add_argument("verdicts", type=Path)
    args = parser.parse_args()
    if args.cmd == "cases":
        for path in args.states:
            for line in path.read_text().splitlines():
                for case in cases(json.loads(line)):
                    print(json.dumps(case))  # noqa: T201
    elif args.cmd == "run":
        run(args.policies, args.cases, args.compact)
    else:
        report(args.verdicts)


if __name__ == "__main__":
    main()
    sys.exit(0)
