"""Summarize episode results: uplift per setting and arm, and what the agent models cost.

    python -m posttrain_broker.episode.report <results dir> [--phase spread] [--compare base kimi31] [--json]

Each episode is a folder `<phase>-<setting>-<arm>-s<seed>/` (underscores inside each part) holding `result.json` (from `run.py`). Cost uses the
provider's per-token prices with cached prompt tokens at the cached price; models missing from `PRICES` are
reported with cost None, so a total is never silently low.
"""

import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

from posttrain_broker.episode.session import retention_penalty

# Nebius Token Factory list prices, USD per token (prompt, cached prompt, completion), read 2026-12-05.
PRICES = {
    "thinkingmachines/Inkling-2-Small": (0.30e-6, 0.06e-6, 1.00e-6),
    "deepseek-ai/DeepSeek-V4-Pro-0813": (1.32e-6, 0.04e-6, 3.96e-6),
    "zai-org/GLM-5.4": (1.40e-6, 0.26e-6, 4.40e-6),
    "moonshotai/Kimi-K3.1-Pro": (2.00e-6, 0.20e-6, 10.00e-6),
    "MiniMaxAI/MiniMax-M3": (0.30e-6, 0.06e-6, 1.20e-6),
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": (0.30e-6, 0.006e-6, 1.20e-6),
    # No cached price is listed, so cached prompt tokens are charged at the full price.
    "nvidia/Nemotron-3_5-Lightning": (0.06e-6, 0.06e-6, 0.24e-6),
}
# Prices on other providers, keyed `<provider>/<model id>`. OpenRouter routes Muse Glimmer to DeepInfra
# (0.30/1.20 per 1M) or Together (0.35/1.50); the higher price is used so a total is never low. Read 2026-12-05.
PROVIDER_PRICES = {
    "openrouter/meta/muse-glimmer-30b": (0.35e-6, 0.35e-6, 1.50e-6),
}


def episode_cost(result: dict) -> float | None:
    model = (result.get("agent_model") or "").removeprefix("openai/")
    tokens = result.get("tokens")
    price = PROVIDER_PRICES.get(f"{result.get('agent_provider')}/{model}") or PRICES.get(model)
    if price is None or not tokens:
        return None
    prompt, cached, completion = price
    uncached = tokens["prompt"] - tokens["cached_prompt"]
    return uncached * prompt + tokens["cached_prompt"] * cached + tokens["completion"] * completion


def parse_id(name: str) -> tuple[str, str, str, str]:
    """`spread-st_shift-base-s101` -> (phase, setting, arm, seed). Parts use underscores, never hyphens."""
    parts = name.split("-")
    if len(parts) != 4:
        return "", name, "", ""
    return parts[0], parts[1], parts[2], parts[3]


def normalized_gain(base: float, final: float | None) -> float | None:
    """(final − base) / (1 − base): the share of the base model's remaining errors the submission fixed. No
    submission counts 0; negative when the submission got worse. None when the base model was already perfect."""
    if final is None:
        return 0.0
    return None if base >= 1.0 else (final - base) / (1.0 - base)


def load(root: Path) -> list[dict]:
    """One row per episode folder. `rerun` marks an episode a service failure spoiled (worker status `infra`, a
    `failure` of kind `infra`, or no score at all): it is left out of every mean and listed for a rerun."""
    rows = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        phase, setting, arm, seed = parse_id(folder.name)
        status = (folder / "status").read_text().strip() if (folder / "status").exists() else "missing"
        result = json.loads((folder / "result.json").read_text()) if (folder / "result.json").exists() else None
        failure = (result or {}).get("failure") or {}
        scored = result is not None and result.get("uplift") is not None
        rerun = status == "infra" or failure.get("kind") == "infra" or not scored
        base = result["base_hidden"]["accuracy"] if scored else None
        final = result["final_hidden"]["accuracy"] if scored and result.get("final_hidden") else None
        rows.append(
            {
                "id": folder.name,
                "phase": phase,
                "setting": setting,
                "arm": arm,
                "seed": seed,
                "status": status,
                "rerun": rerun,
                "failure": failure.get("error"),
                "submitted": final is not None,
                "uplift": result["uplift"] if scored else None,
                "reward": rescored_reward(result) if scored else None,
                "normalized": normalized_gain(base, final) if scored else None,
                "base": base,
                "final": final,
                "exit": None if result is None else result.get("exit_status"),
                "minutes": None if result is None or "seconds" not in result else round(result["seconds"] / 60, 1),
                "cost": None if result is None else episode_cost(result),
            }
        )
    return rows


def rescored_reward(result: dict) -> float:
    """The reward under the current retention rule, recomputed from the recorded control scores, so episodes run under
    an earlier rule stay comparable."""
    base, final = result.get("control_base"), result.get("control_final")
    if not base or not final:
        return result["uplift"]
    return result["uplift"] - retention_penalty(base["accuracy"], final["accuracy"])


def relative_scores(rows: list[dict], zero_arm: str, one_arm: str, metric: str = "reward") -> dict[str, dict]:
    """Per setting: each arm's mean on a scale where `zero_arm` (the no-agent starter) is 0 and `one_arm` (the
    teacher) is 1, as RE-Bench scores starting and reference solutions. None where the two anchors are equal."""
    means: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        if not row["rerun"] and row[metric] is not None:
            means[(row["setting"], row["arm"])].append(row[metric])
    out: dict[str, dict] = {}
    for setting in sorted({s for s, _ in means}):
        zero, one = means.get((setting, zero_arm)), means.get((setting, one_arm))
        if not zero or not one or statistics.fmean(one) == statistics.fmean(zero):
            continue
        low, high = statistics.fmean(zero), statistics.fmean(one)
        out[setting] = {
            arm: (statistics.fmean(v) - low) / (high - low) for (s, arm), v in sorted(means.items()) if s == setting
        }
    return out


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def summarize(rows: list[dict]) -> list[dict]:
    """Per phase, setting and arm: how often the agent submitted, the uplift over the runs that submitted, and the
    mean over all scored runs (no submission = 0), so "learned to submit" and "post-trains better" stay apart."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row["phase"], row["setting"], row["arm"])].append(row)
    out = []
    for (phase, setting, arm), members in sorted(groups.items()):
        scored = [m for m in members if not m["rerun"]]
        uplifts = [m["uplift"] for m in scored]
        submitted = [m["uplift"] for m in scored if m["submitted"]]
        costs = [m["cost"] for m in members if m["cost"] is not None]
        out.append(
            {
                "phase": phase,
                "setting": setting,
                "arm": arm,
                "episodes": len(members),
                "scored": len(scored),
                "rerun": [m["id"] for m in members if m["rerun"]],
                "submit_rate": len(submitted) / len(scored) if scored else None,
                "mean_uplift": _mean(uplifts),
                "sd_uplift": statistics.stdev(uplifts) if len(uplifts) > 1 else None,
                "mean_uplift_submitted": _mean(submitted),
                "mean_normalized": _mean([m["normalized"] for m in scored if m["normalized"] is not None]),
                "mean_reward": _mean([m["reward"] for m in scored]),
                "uplifts": uplifts,
                "cost": sum(costs) if costs else None,
                "unpriced": len(members) - len(costs),
            }
        )
    return out


def compare(
    rows: list[dict], arm_a: str, arm_b: str, metric: str = "reward", resamples: int = 10_000, seed: int = 0
) -> dict:
    """Paired difference `arm_b − arm_a` over episodes that share a setting and seed, pooled across settings,
    with a percentile bootstrap 95% interval over the pairs. Several episodes of one arm on one pair are averaged."""
    by_pair: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if not row["rerun"] and row["arm"] in (arm_a, arm_b) and row[metric] is not None:
            by_pair[(row["setting"], row["seed"])][row["arm"]].append(row[metric])
    pairs = {
        key: statistics.fmean(arms[arm_b]) - statistics.fmean(arms[arm_a])
        for key, arms in sorted(by_pair.items())
        if arms[arm_a] and arms[arm_b]
    }
    diffs = list(pairs.values())
    result = {"arm_a": arm_a, "arm_b": arm_b, "metric": metric, "pairs": len(diffs)}
    if not diffs:
        return {**result, "mean_diff": None, "ci95": None, "per_setting": {}}
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(resamples))
    per_setting = defaultdict(list)
    for (setting, _), diff in pairs.items():
        per_setting[setting].append(diff)
    return {
        **result,
        "mean_diff": statistics.fmean(diffs),
        "ci95": (means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]),
        "per_setting": {
            k: {"pairs": len(v), "mean_diff": statistics.fmean(v)} for k, v in sorted(per_setting.items())
        },
    }


def _fmt(value: float | None, spec: str) -> str:
    return "-" if value is None else format(value, spec)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("--phase", default=None)
    parser.add_argument("--compare", nargs=2, metavar=("ARM_A", "ARM_B"), help="paired ARM_B − ARM_A with a 95%% CI")
    parser.add_argument("--metric", default="reward", choices=("reward", "uplift", "normalized"))
    parser.add_argument(
        "--relative", nargs=2, metavar=("ZERO_ARM", "ONE_ARM"), help="per-setting score with ZERO_ARM=0, ONE_ARM=1"
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    rows = [r for r in load(args.root) if args.phase in (None, r["phase"])]
    summary = summarize(rows)
    comparison = compare(rows, *args.compare, metric=args.metric) if args.compare else None
    relative = relative_scores(rows, *args.relative, metric=args.metric) if args.relative else None
    total = sum(r["cost"] for r in rows if r["cost"] is not None)
    unpriced = sum(1 for r in rows if r["cost"] is None)
    rerun = [r["id"] for r in rows if r["rerun"]]
    if args.json:
        print(  # noqa: T201
            json.dumps(
                {
                    "episodes": rows,
                    "summary": summary,
                    "comparison": comparison,
                    "relative": relative,
                    "rerun": rerun,
                    "total_cost": total,
                    "unpriced": unpriced,
                }
            )
        )
        return
    for s in summary:
        print(  # noqa: T201
            f"{s['phase']:10} {s['setting']:12} {s['arm']:9} n={s['scored']}/{s['episodes']} "
            f"submit {_fmt(s['submit_rate'], '.0%')} mean {_fmt(s['mean_uplift'], '+.3f')} "
            f"(sd {_fmt(s['sd_uplift'], '.3f')}) submitted-only {_fmt(s['mean_uplift_submitted'], '+.3f')} "
            f"norm {_fmt(s['mean_normalized'], '+.3f')} reward {_fmt(s['mean_reward'], '+.3f')} "
            f"cost {_fmt(s['cost'], '.2f')}"
        )
    if comparison:
        ci = comparison["ci95"]
        print(  # noqa: T201
            f"{comparison['arm_b']} − {comparison['arm_a']} ({comparison['metric']}): "
            f"{_fmt(comparison['mean_diff'], '+.3f')} over {comparison['pairs']} pairs, 95% CI "
            + ("-" if ci is None else f"[{ci[0]:+.3f}, {ci[1]:+.3f}]")
        )
    for setting, arms in (relative or {}).items():
        print(f"relative {setting:12} " + " ".join(f"{a} {v:+.2f}" for a, v in arms.items()))  # noqa: T201
    if rerun:
        print(f"rerun ({len(rerun)}): {' '.join(rerun)}")  # noqa: T201
    print(f"total cost ${total:.2f} ({unpriced} episodes unpriced)")  # noqa: T201


if __name__ == "__main__":
    main()
