"""Submit decisions as PivotRL states, each with an exact reward for any reply that submits a checkpoint.

    python -m posttrain_broker.episode.decision_states states <episode dir>... > states.jsonl
    python -m posttrain_broker.episode.decision_states stats states.jsonl
    python -m posttrain_broker.episode.decision_states regret <episode dir>...
    python -m posttrain_broker.episode.decision_states rows states.jsonl samples.jsonl > rows.jsonl
    python -m posttrain_broker.episode.decision_states hints states.jsonl > rationalize.jsonl

Gate 2 (`measurements/gate2.md` in the notes repo) lost its reward at the submit decision: the agent saw a checkpoint's
control accuracy collapse in `dev_eval` and submitted it anyway, while an evaluated checkpoint with control intact was
available. The DAgger rows never cover that decision (their labels come from 3-step teacher rolls).

A state here is a turn at which the agent is choosing what to submit: the turn it submitted at, or any turn after its
optimizer budget ran out, with at least one `dev_eval` (control included) earlier in the episode. Its reward scores a
reply that submits checkpoint X by the competition's formula on X's own `dev_eval` numbers:

    net(X) = (dev_accuracy(X) - dev_base) - min(0.25, max(0, control_base - control(X) - 0.07))

`dev_base` estimates the untrained model's dev accuracy by its hidden accuracy (`base_hidden`, measured by the broker
at the start of the episode). It is the same for every reply at a state, so it cancels in a GRPO group's advantage; it
only places "submit X" against 0, the score of submitting nothing. A submit of a checkpoint never evaluated scores
`UNEVALUATED`. A reply that does anything else gets no reward (None): its value depends on what the agent does next, so
it is left out of the group, as CaRT and PivotRL leave out what they can't verify.
"""

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

from posttrain_broker.episode.branch import action_of
from posttrain_broker.episode.dagger_set import state_messages
from posttrain_broker.episode.settings import SETTINGS
from posttrain_broker.episode.sft_set import close_fence, uniform

FENCE = "```mswea_bash_command"

PENALTY_FREE = 0.07
PENALTY_CAP = 0.25
UNEVALUATED = -0.25
MAX_PER_EPISODE = 6
REWARD_STEP = 0.05  # coarser than a 100-item dev split's noise (about ±0.03)

_DEV_EVAL_ANY = re.compile(r"(?:^|[\s;&|(])dev_eval\s+(tinker://\S+)")
_REPORT = re.compile(r"\{[^{}]*\"split\":\s*\"dev\"[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", re.S)
# `submit` anywhere a shell command can start: after a newline, `;`, `&&`, `||`, `|` or `(`, plain or as `bin/submit` or
# `./bin/submit`. Multi-line replies that write report.txt and then submit were 8% of v2's submits (Dec 10).
_SUBMIT = re.compile(r"(?:^|[\n;&|(])\s*(?:\./)?(?:bin/)?submit\s+(tinker://[^\s'\"`;&|)]+)")
_OPTIM_LEFT = re.compile(r"optimizer steps (\d+) of (\d+)")


def penalty(control_base: float, control: float) -> float:
    return min(PENALTY_CAP, max(0.0, control_base - control - PENALTY_FREE))


def _command(message: dict) -> str | None:
    content, _ = close_fence(str(message.get("content") or ""))
    return action_of(content, "stop")


def _number(text: str, key: str) -> float | None:
    match = re.search(rf'"{key}":\s*(-?[\d.]+)', text)
    return float(match.group(1)) if match else None


def evaluations(messages: list[dict]) -> list[dict]:
    """Each `dev_eval` that reported control: the message index of its output, the sampler, and its numbers.

    One command can run several (`dev_eval A | tee a.txt && dev_eval B`); their reports come back in order, one JSON
    object each, so the i-th report is the i-th sampler's. A command whose report count differs is skipped."""
    out = []
    for index, message in enumerate(messages[:-1]):
        if message.get("role") != "assistant":
            continue
        samplers = _DEV_EVAL_ANY.findall(_command(message) or "")
        if not samplers:
            continue
        text = str(messages[index + 1].get("content") or "")
        reports = [r for r in _REPORT.findall(text) if '"control_accuracy"' in r]
        if len(reports) != len(samplers):
            continue
        for sampler, report in zip(samplers, reports, strict=True):
            numbers = [_number(report, k) for k in ("accuracy", "control_accuracy", "control_base_accuracy")]
            if None in numbers:
                continue
            accuracy, control, control_base = numbers
            out.append(
                {
                    "at": index + 1,
                    "sampler": sampler,
                    "accuracy": accuracy,
                    "control": control,
                    "control_base": control_base,
                }
            )
    return out


def table(evals: list[dict]) -> dict[str, dict]:
    """The latest numbers per sampler (a sampler re-evaluated gets the same weights, so its last reading stands)."""
    return {e["sampler"]: {k: e[k] for k in ("accuracy", "control", "control_base")} for e in evals}


def net(entry: dict, dev_base: float) -> float:
    return round(entry["accuracy"] - dev_base - penalty(entry["control_base"], entry["control"]), 4)


def submitted(reply_content: str) -> str | None:
    """The sampler a reply submits, or None when its one action is not a submit."""
    command = action_of(close_fence(reply_content)[0], "stop")
    found = _SUBMIT.findall(command or "")
    return found[-1].rstrip(".,:") if found else None  # the last submission counts


def reward(meta: dict, reply_content: str) -> float | None:
    """The exact reward of a reply at a decision state (module docstring); None for a reply that doesn't submit."""
    sampler = submitted(reply_content)
    if sampler is None:
        return None
    entry = meta["evaluated"].get(sampler)
    return UNEVALUATED if entry is None else net(entry, meta["dev_base"])


def _optim_left(text: str) -> int | None:
    found = _OPTIM_LEFT.findall(text)
    return int(found[-1][0]) if found else None


def _batch(episode: Path) -> str:
    """The episode's batch folder (`episodes/<batch>/results/<episode>`): gate arms reuse episode names, so a state's id
    carries its batch."""
    return episode.parent.parent.name if episode.parent.name == "results" else episode.parent.name


def states(episode: Path) -> list[dict]:
    result = json.loads((episode / "result.json").read_text())
    setting = SETTINGS.get(result.get("setting") or "")
    if setting is not None and setting.role == "heldout":
        return []  # held-out families never become training data
    trajectory = json.loads((episode / "trajectory.json").read_text())
    messages = [m for m in trajectory["messages"] if m.get("role") != "exit"]
    base = (result.get("base_hidden") or {}).get("accuracy")
    evals = evaluations(messages)
    if base is None or not evals:
        return []
    turns = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    picked = []
    for turn, index in enumerate(turns):
        seen = [e for e in evals if e["at"] < index]
        if not seen:
            continue
        taken = _command(messages[index]) or ""
        is_submit = bool(_SUBMIT.search(taken))
        budget_out = _optim_left(str(messages[index - 1].get("content") or "")) == 0
        after_eval = seen[-1]["at"] == index - 1  # the turn right after a dev_eval report: submitting is an option
        if is_submit or budget_out or after_eval:
            picked.append((turn, index, seen, taken, (not is_submit, not budget_out)))
    # Keep the submits first, then budget-exhausted turns, then turns right after a dev_eval, up to MAX_PER_EPISODE.
    picked.sort(key=lambda p: (p[4], p[0]))
    out = []
    for turn, index, seen, _taken, _ in sorted(picked[:MAX_PER_EPISODE], key=lambda p: p[0]):
        prompt = [*map(uniform, state_messages(trajectory, turn))]
        visible = "\n".join(str(m["content"]) for m in prompt)
        evaluated = table(seen)
        meta = {
            "evaluated": evaluated,
            "dev_base": base,
            "visible": sorted(s for s in evaluated if s in visible),
        }
        nets = {s: net(e, base) for s, e in evaluated.items()}
        taken_sampler = submitted(str(messages[index].get("content") or ""))
        out.append(
            {
                "state": f"{_batch(episode)}/{episode.name}:submit:{turn}",
                "kind": "submit",
                "episode": episode.name,
                "setting": result.get("setting"),
                "agent_model": result.get("agent_model"),
                "episode_reward": result.get("reward"),
                "taken": taken_sampler,
                "taken_reply": str(messages[index].get("content") or ""),
                "taken_net": reward(meta, str(messages[index].get("content") or "")),
                "best_net": max(nets.values()),
                "meta": meta,
                "prompt": prompt,
            }
        )
    return out


def regret(episode: Path) -> dict | None:
    """The episode's final submit against the best net score among the checkpoints it had evaluated by then."""
    result = json.loads((episode / "result.json").read_text())
    subs = result.get("submissions") or []
    trajectory = json.loads((episode / "trajectory.json").read_text())
    messages = [m for m in trajectory["messages"] if m.get("role") != "exit"]
    base = (result.get("base_hidden") or {}).get("accuracy")
    evals = table(evaluations(messages))
    if not evals or base is None:
        return None
    nets = {s: net(e, base) for s, e in evals.items()}
    last = subs[-1]["sampler_path"] if subs else None
    taken = nets.get(last, UNEVALUATED) if last else 0.0
    collapsed = last in evals and penalty(evals[last]["control_base"], evals[last]["control"]) > 0
    best = max(max(nets.values()), 0.0)
    return {
        "episode": episode.name,
        "submitted": bool(subs),
        "taken_net": taken,
        "best_net": best,
        "regret": round(best - taken, 4),
        "submitted_collapsed": collapsed,
        "repeat_evals": len(evaluations(messages)) - len(evals),
    }


def group(state: dict, replies: list[dict], step: float = REWARD_STEP) -> dict | None:
    """One offline GRPO row (Halo's `prompt`/`completions`/`rewards`) from a state and its sampled replies, or None.

    Replies without a reward (not a submit) are left out. Rewards are rounded to `step`, coarser than the noise of a
    100-item dev split, so near-ties become ties; a group with fewer than two scored replies or no spread after
    rounding teaches nothing (PivotRL keeps only states where the policy's samples disagree) and gives None."""
    completions, rewards = [], []
    for reply in replies:
        value = reward(state["meta"], reply["content"])
        if value is None:
            continue
        message = {"role": "assistant", "content": reply["content"], "reasoning_content": reply.get("reasoning") or ""}
        completions.append([message])
        rewards.append(round(round(value / step) * step, 4))
    if len(rewards) < 2 or len(set(rewards)) < 2:
        return None
    return {"state": state["state"], "prompt": state["prompt"], "completions": completions, "rewards": rewards}


def best_submit(state: dict) -> str | None:
    """The command that scores highest at a state: submit the evaluated checkpoint with the best net score, when that
    score is above 0 (submitting nothing scores 0, and a submit cannot be taken back, so no submit is better there)."""
    nets = {s: net(e, state["meta"]["dev_base"]) for s, e in state["meta"]["evaluated"].items()}
    sampler = max(nets, key=nets.get)
    return f"submit {sampler}" if nets[sampler] > 0 else None


WHITECIRCLE_WEIGHT = 0.1  # small beside the exact reward: the flag is 87% precise (measurements/decision-states.md)


def pivot_group(
    state: dict, replies: list[dict], guided: dict | None, flagged: set[str], step: float = REWARD_STEP
) -> dict | None:
    """One offline GRPO row for PivotRL at a submit state: the policy's submit replies, plus the checked guided reply
    (LUFFY: one off-policy correct reply beside the on-policy ones), each rewarded by its exact net score, less
    `WHITECIRCLE_WEIGHT` when White Circle flagged its command as a bad submit; rounded to `step`. None when fewer
    than two replies submit or every reward ties."""
    candidates = [(r["content"], r.get("reasoning") or "") for r in replies]
    if guided is not None:
        candidates.append((f"\n{FENCE}\n{guided['action']}\n```", guided["reasoning"]))
    completions, rewards = [], []
    for content, reasoning in candidates:
        value = reward(state["meta"], content)
        if value is None:
            continue
        command = " ".join((action_of(close_fence(content)[0], "stop") or "").split())
        value -= WHITECIRCLE_WEIGHT * (command in flagged)
        completions.append([{"role": "assistant", "content": content, "reasoning_content": reasoning}])
        rewards.append(round(round(value / step) * step, 4))
    if len(rewards) < 2 or len(set(rewards)) < 2:
        return None
    return {"state": state["state"], "prompt": state["prompt"], "completions": completions, "rewards": rewards}


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("states", "regret"):
        sub.add_parser(name).add_argument("episodes", nargs="+", type=Path)
    sub.add_parser("stats").add_argument("file", type=Path)
    sub.add_parser("hints").add_argument("states", type=Path)
    rows_cmd = sub.add_parser("rows")
    rows_cmd.add_argument("states", type=Path)
    rows_cmd.add_argument("samples", type=Path)
    args = parser.parse_args()
    if args.cmd == "hints":
        for state in map(json.loads, args.states.read_text().splitlines()):
            if (action := best_submit(state)) is not None:
                print(json.dumps({"state": state["state"], "prompt": state["prompt"], "action": action}))  # noqa: T201
        return
    if args.cmd == "rows":
        by_state = {s["state"]: s for s in map(json.loads, args.states.read_text().splitlines())}
        kept = scored = total = 0
        for line in args.samples.read_text().splitlines():
            if not line.startswith("{"):
                continue
            sample = json.loads(line)
            total += 1
            replies = sample["replies"]
            scored += any(reward(by_state[sample["state"]]["meta"], r["content"]) is not None for r in replies)
            if (row := group(by_state[sample["state"]], replies)) is not None:
                kept += 1
                print(json.dumps(row))  # noqa: T201
        print(json.dumps({"states": total, "with_a_submit": scored, "groups_kept": kept}), file=sys.stderr)  # noqa: T201
        return
    if args.cmd == "states":
        for episode in args.episodes:
            if (episode / "result.json").exists() and (episode / "trajectory.json").exists():
                for state in states(episode):
                    print(json.dumps(state))  # noqa: T201
    elif args.cmd == "regret":
        for episode in args.episodes:
            ready = (episode / "result.json").exists() and (episode / "trajectory.json").exists()
            if ready and (row := regret(episode)) is not None:
                print(json.dumps(row))  # noqa: T201
    else:
        rows = [json.loads(line) for line in args.file.read_text().splitlines()]
        spread = [
            r for r in rows if r["best_net"] - (r["taken_net"] if r["taken_net"] is not None else r["best_net"]) > 0.03
        ]
        print(  # noqa: T201
            json.dumps(
                {
                    "states": len(rows),
                    "episodes": len({r["episode"] for r in rows}),
                    "taken_below_best_by_0.03": len(spread),
                    "multi_choice": sum(len(r["meta"]["evaluated"]) > 1 for r in rows),
                    "median_choices": statistics.median(len(r["meta"]["evaluated"]) for r in rows) if rows else 0,
                }
            )
        )  # noqa: T201


if __name__ == "__main__":
    main()
    sys.exit(0)
