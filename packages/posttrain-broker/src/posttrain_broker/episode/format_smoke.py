"""Format smoke for a trained policy: does it reply like base Lightning, before any episode is spent on it?

    python -m posttrain_broker.episode.format_smoke states <episode dir>... > states.jsonl
    # sample base and the checkpoint at those states: deploy/modal/score_labels.py --mode sample [--model PATH]
    python -m posttrain_broker.episode.format_smoke report samples-base.jsonl samples-<checkpoint>.jsonl

`states` takes, from each episode, its opening turn, the turn right after its first failed command and a turn in the
middle, as the agent saw them (`dagger_set.state_messages`). `report` counts, per file, the replies the harness can't
use or that carry what gate 1's model learned (`measurements/gate1.md` in the notes repo): no single action, text after
the action, a `<thought` tag, a made-up `<returncode>`, a pseudo-tag wrapper before the action; and the median reasoning
length at each kind of state.
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

from posttrain_broker.episode.branch import action_of
from posttrain_broker.episode.dagger_set import FENCE, TAG_WRAPPER, state_messages
from posttrain_broker.episode.rows import failed
from posttrain_broker.episode.sft_set import uniform


def states(episode: Path) -> list[dict]:
    trajectory = json.loads((episode / "trajectory.json").read_text())
    messages = [m for m in trajectory["messages"] if m.get("role") != "exit"]
    turns = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    if not turns:
        return []
    after_failure = next(
        (n + 1 for n, i in enumerate(turns[:-1]) if failed(messages[i + 1] if i + 1 < len(messages) else None)), None
    )
    picks = {"opening": 0, "after_failure": after_failure, "middle": len(turns) // 2}
    out = []
    for kind, turn in picks.items():
        if turn is None or turn >= len(turns) or (kind == "middle" and turn in (0, after_failure)):
            continue
        prompt = [*map(uniform, state_messages(trajectory, turn))]
        out.append({"state": f"{episode.name}:{kind}:{turn}", "kind": kind, "prompt": prompt})
    return out


def measure(reply: dict) -> dict:
    content = reply.get("content") or ""
    command = action_of(content, reply.get("finish_reason"))
    after = ""
    if command is not None and FENCE in content:
        rest = content[content.index(FENCE) :]
        after = rest.split("\n```", 1)[1] if "\n```" in rest else ""
    head = content[: content.index(FENCE)] if FENCE in content else content
    return {
        "no_single_action": command is None,
        "text_after_action": bool(after.strip()),
        "thought_tag": "<thought" in content,
        "made_up_returncode": "<returncode>" in content,
        "tag_wrapper": bool(TAG_WRAPPER.search(head)),
        "reasoning_chars": len(reply.get("reasoning") or ""),
    }


def report(path: Path) -> dict:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]
    measured = [(row["state"].split(":")[1], measure(reply)) for row in rows for reply in row["replies"]]
    flags = ("no_single_action", "text_after_action", "thought_tag", "made_up_returncode", "tag_wrapper")
    out = {"replies": len(measured), **{flag: sum(m[flag] for _, m in measured) for flag in flags}}
    for kind in ("opening", "after_failure", "middle"):
        lengths = [m["reasoning_chars"] for k, m in measured if k == kind]
        out[f"reasoning_median/{kind}"] = statistics.median(lengths) if lengths else None
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    pick = sub.add_parser("states")
    pick.add_argument("episodes", nargs="+", type=Path)
    rep = sub.add_parser("report")
    rep.add_argument("samples", nargs="+", type=Path)
    args = parser.parse_args()
    if args.command == "states":
        for episode in args.episodes:
            for state in states(episode):
                sys.stdout.write(json.dumps(state) + "\n")
    else:
        for path in args.samples:
            sys.stdout.write(json.dumps({"file": path.name, **report(path)}) + "\n")


if __name__ == "__main__":
    main()
