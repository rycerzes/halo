"""Write a batch of episode specs for the workers, from setting names, with the same seeds for every arm.

    python -m posttrain_broker.episode.queue --out queues --phase base1 --seeds 101 102 103 \\
        --arms glimmer=meta/muse-glimmer-30b@openrouter kimi=moonshotai/Kimi-K3.1-Pro@nebius starter=scripted-starter \\
        [--settings kk_shift cal_kind] [--queues va vb] [--extra "--optim-steps 60"]

Each spec is `<queue>/<phase>-<setting>-<arm>-s<seed>.args`, one line of `episode.run` arguments, the name
`report.py` parses. Arms share seeds, so `report --compare` pairs them. Specs are spread round-robin over the
queues. Held-out settings are left out unless named.
"""

import argparse
import itertools
import re
from pathlib import Path

from posttrain_broker.episode.run import SCRIPTED
from posttrain_broker.episode.settings import SETTINGS
from posttrain_broker.providers import PROVIDERS

_NAME = re.compile(r"^[a-z0-9_]+$")  # parts of an episode id are joined with hyphens


def arm_args(spec: str) -> tuple[str, str]:
    """`name=model[@provider]` -> (name, episode.run arguments for the agent)."""
    name, sep, target = spec.partition("=")
    if not sep or not _NAME.match(name):
        raise ValueError(f"arm {spec!r}: expected name=model[@provider], name of a-z, 0-9 and _")
    model, _, provider = target.partition("@")
    if model in SCRIPTED:
        if provider:
            raise ValueError(f"arm {name}: {model} runs no model, so it takes no provider")
        return name, f"--agent-model {model}"
    if provider not in PROVIDERS:
        raise ValueError(f"arm {name}: provider {provider!r} is not one of {sorted(PROVIDERS)}")
    if not model or any(c.isspace() for c in model):
        raise ValueError(f"arm {name}: model {model!r} must be one word (the worker splits specs on whitespace)")
    return name, f"--agent-model openai/{model} --agent-provider {provider}"


def specs(phase: str, settings: list[str], arms: list[str], seeds: list[int], extra: str = "") -> dict[str, str]:
    """Episode id -> `episode.run` arguments, for every setting x arm x seed."""
    if not _NAME.match(phase):
        raise ValueError(f"phase {phase!r}: use a-z, 0-9 and _")
    unknown = [s for s in settings if s not in SETTINGS]
    if unknown:
        raise ValueError(f"unknown settings {unknown}; known: {sorted(SETTINGS)}")
    parsed = [arm_args(a) for a in arms]
    if len({name for name, _ in parsed}) != len(parsed):
        raise ValueError("arm names must differ")
    out = {}
    for setting, (name, agent), seed in itertools.product(settings, parsed, seeds):
        out[f"{phase}-{setting}-{name}-s{seed}"] = f"--setting {setting} --seed {seed} {agent} {extra}".strip()
    return out


def write(out: Path, batch: dict[str, str], queues: list[str]) -> None:
    for index, (episode_id, args) in enumerate(sorted(batch.items())):
        folder = out / queues[index % len(queues)]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{episode_id}.args").write_text(args + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", required=True)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--settings", nargs="+", default=sorted(n for n, s in SETTINGS.items() if s.role == "train"))
    parser.add_argument("--queues", nargs="+", default=["va", "vb"])
    parser.add_argument("--extra", default="", help="more episode.run arguments for every spec")
    args = parser.parse_args()
    try:
        batch = specs(args.phase, args.settings, args.arms, args.seeds, args.extra)
    except ValueError as error:
        parser.error(str(error))
    write(args.out, batch, args.queues)
    print(f"{len(batch)} specs in {args.out} over {len(args.queues)} queues")  # noqa: T201


if __name__ == "__main__":
    main()
