"""Our episodes' trajectories in ATIF: `python -m posttrain_broker.harbor.atif EPISODE_DIR... --out DIR`.

Each episode folder (`run.py --out`) holds mini-swe-agent's `trajectory.json` and `result.json`. Harbor's own
converter (`convert_mini_swe_agent_to_atif`, the one its mini-swe-agent agent uses) writes the ATIF steps; the
episode's identity and score go in `extra` and `notes`. Every output is checked with Harbor's `TrajectoryValidator`.
Needs `harbor` installed beside this package.
"""

import argparse
import json
import sys
from pathlib import Path

from harbor.agents.installed.mini_swe_agent import convert_mini_swe_agent_to_atif
from harbor.utils.trajectory_validator import TrajectoryValidator

RESULT_FIELDS = (
    "setting",
    "task",
    "tier",
    "hidden_tiers",
    "agent_model",
    "exit_status",
    "uplift",
    "retention_penalty",
    "reward",
    "failure",
)


def convert(episode: Path) -> dict:
    """The episode's ATIF trajectory, with its setting, seed and score."""
    native = json.loads((episode / "trajectory.json").read_text())
    trajectory = convert_mini_swe_agent_to_atif(native, session_id=episode.name).to_json_dict()
    result_path = episode / "result.json"
    result = json.loads(result_path.read_text()) if result_path.exists() else {}
    episode_fields = {k: result.get(k) for k in RESULT_FIELDS if k in result}
    episode_fields["submitted"] = bool(result.get("submissions"))
    agent = trajectory.setdefault("agent", {})
    agent["extra"] = {**(agent.get("extra") or {}), "episode": episode_fields}
    return trajectory


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("episodes", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    failed = 0
    for episode in args.episodes:
        if not (episode / "trajectory.json").exists():
            print(f"skip {episode}: no trajectory.json")  # noqa: T201
            continue
        trajectory = convert(episode)
        validator = TrajectoryValidator()
        if not validator.validate(trajectory):
            failed += 1
            print(f"INVALID {episode.name}: {validator.errors[:3]}")  # noqa: T201
            continue
        (args.out / f"{episode.name}.atif.json").write_text(json.dumps(trajectory, indent=1))
    print(f"{len(args.episodes) - failed} converted, {failed} invalid")  # noqa: T201
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
