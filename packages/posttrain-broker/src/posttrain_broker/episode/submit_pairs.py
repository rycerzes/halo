"""DPO pairs at submit states: the checked guided reply over a wrong submit, for DPO with an SFT anchor.

    python -m posttrain_broker.episode.submit_pairs STATES SAMPLES GUIDED HELDOUT > pairs.jsonl

PivotRL round 1 (`measurements/pivot1.md`) scored only submit replies, so every completion in a group was a submit and
the shared direction was "submit" (likelihood displacement, `research/post-pivot1/01-diagnosis.md`); and it trained
v2 replies carrying `<thinking>` pseudo-tags, which taught a malformed `</thinking` close. Pairs fix both: chosen and
rejected are both submits, so the shared tokens cancel in the pair, and every reply with a pseudo-tag or a `</think>`
in its reasoning is dropped. An SFT term on the chosen reply (`loss_type: [sigmoid, sft]`) keeps its probability from
falling with the rejected one (IRPO; Agentic-DPO, arXiv 2607.10601).

Three sources, each kept apart in `source`:
- `own`: at a state with a guided reply (`submit_reasoning.py`), each distinct wrong submit v2 sampled there (more
  than `MARGIN` below the guided reply's exact reward).
- `twin`: CaRT's counterfactual pairs (arXiv 2510.08517). An edited state and its original differ in one
  `control_accuracy`, and their best submits differ; at each, the guided reply of the other one is the rejected
  reply (the right command for the twin, here worse by more than `MARGIN`).
- `own_both`: v2's own correct submit over its own wrong one at the same state: no teacher style on either side.
States from the held-out episodes are excluded.

Both sides of a pair are kept alike in everything but the decision (an audit of the first set, Dec 10, found the
chosen side always without visible text and with short reasoning, the rejected side often with both): a reply with
visible text before the action, reasoning longer than `MAX_REASONING`, a pseudo-tag, or words of a hint, a draft or
"the user" is not used on either side; duplicate pairs are dropped; a state whose last observation is a successful
submit is skipped (submitting again teaches nothing).
"""

import json
import re
import sys
from pathlib import Path

from posttrain_broker.episode.branch import action_of
from posttrain_broker.episode.dagger_set import TAG_WRAPPER
from posttrain_broker.episode.decision_states import FENCE, net, reward
from posttrain_broker.episode.sft_set import close_fence

MARGIN = 0.05
MAX_REASONING = 2700  # the longest checked guided reasoning (2,636 characters)
_PSEUDO = re.compile(r"<\s*/?\s*(?:think|thought)", re.I)
_LEAK = re.compile(
    r"\bdraft\b|\brewrit|\btranscript|\breviewer|\bthe agent\b|the user|\bhint\b|told to|instructed", re.I
)


def clean(content: str, reasoning: str) -> bool:
    """No visible text before the action, no pseudo-tag or think tag, no tag wrapper, no leak words, reasoning of a
    length the guided replies have."""
    head = content.split(FENCE, 1)[0]
    return (
        not head.strip()
        and not _PSEUDO.search(content + reasoning)
        and not TAG_WRAPPER.search(head)
        and not _LEAK.search(reasoning)
        and 0 < len(reasoning) <= MAX_REASONING
    )


def just_submitted(state: dict) -> bool:
    return '"submitted":' in str(state["prompt"][-1]["content"])


def message(content: str, reasoning: str) -> list[dict]:
    return [{"role": "assistant", "content": content, "reasoning_content": reasoning}]


def guided_reply(guided: dict) -> tuple[str, str]:
    return f"\n{FENCE}\n{guided['action']}\n```", guided["reasoning"]


def pairs(states: dict, samples: dict, guided: dict, held_episodes: set[str]) -> list[dict]:
    out = []
    for key, state in states.items():
        if key.split(":")[0] in held_episodes or just_submitted(state):
            continue
        replies = [r for r in samples.get(key, {}).get("replies", []) if clean(r["content"], r.get("reasoning") or "")]
        scored = [(r, reward(state["meta"], r["content"])) for r in replies]
        scored = [(r, v) for r, v in scored if v is not None]
        top = max(net(e, state["meta"]["dev_base"]) for e in state["meta"]["evaluated"].values())
        if scored and max(v for _, v in scored) >= top - 0.005:  # v2 itself found the best submit here
            best = max(v for _, v in scored)
            right = next(r for r, v in scored if v == best)
            wrong = set()
            for reply, value in scored:
                command = " ".join((action_of(close_fence(reply["content"])[0], "stop") or "").split())
                if best - value > MARGIN and command not in wrong:
                    wrong.add(command)
                    out.append(_row(state, (right["content"], right.get("reasoning") or ""),
                                    (reply["content"], reply.get("reasoning") or ""), "own_both", best, value))  # fmt: skip
        if key not in guided:
            continue
        chosen = guided_reply(guided[key])
        if not clean(*chosen):
            continue
        good = reward(state["meta"], chosen[0])
        seen = set()
        for reply in samples.get(key, {}).get("replies", []):
            value = reward(state["meta"], reply["content"])
            command = " ".join((action_of(close_fence(reply["content"])[0], "stop") or "").split())
            if value is None or good - value <= MARGIN or command in seen:
                continue
            if not clean(reply["content"], reply.get("reasoning") or ""):
                continue
            seen.add(command)
            out.append(_row(state, chosen, (reply["content"], reply.get("reasoning") or ""), "own", good, value))
        twin = state.get("source") if state.get("kind") == "counterfactual" else None
        twins = [twin] if twin else [k for k, s in states.items() if s.get("source") == key]
        for other in twins:
            if other in guided and other.split(":")[0] not in held_episodes:
                rejected = guided_reply(guided[other])
                value = reward(state["meta"], rejected[0])
                if value is not None and good - value > MARGIN and clean(*rejected):
                    out.append(_row(state, chosen, rejected, "twin", good, value))
    return out


def _row(
    state: dict, chosen: tuple[str, str], rejected: tuple[str, str], source: str, good: float, bad: float
) -> dict:
    return {"prompt": state["prompt"], "chosen": message(*chosen), "rejected": message(*rejected),
            "state": state["state"], "source": source, "kind": state["kind"], "margin": round(good - bad, 4)}  # fmt: skip


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]


def main() -> None:
    states_path, samples_path, guided_path, held_path = map(Path, sys.argv[1:5])
    states = {s["state"]: s for s in _lines(states_path)}
    samples = {s["state"]: s for s in _lines(samples_path)}
    guided = {g["state"]: g for g in _lines(guided_path)}
    held = {s["state"].split(":")[0] for s in _lines(held_path)}
    seen = set()
    for row in pairs(states, samples, guided, held):
        key = (row["state"], row["chosen"][0]["content"], row["chosen"][0]["reasoning_content"],
               row["rejected"][0]["content"], row["rejected"][0]["reasoning_content"])  # fmt: skip
        if key not in seen:
            seen.add(key)
            print(json.dumps(row))  # noqa: T201


if __name__ == "__main__":
    main()
