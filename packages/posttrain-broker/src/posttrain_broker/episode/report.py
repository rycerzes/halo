"""Summarize episode results: uplift per setting and arm, and what the agent models cost.

    python -m posttrain_broker.episode.report <results dir> [--phase spread] [--json]

Each episode is a folder `<phase>-<setting>-<arm>-s<seed>/` (underscores inside each part) holding `result.json` (from `run.py`). Cost uses the
provider's per-token prices with cached prompt tokens at the cached price; models missing from `PRICES` are
reported with cost None, so a total is never silently low.
"""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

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


def load(root: Path) -> list[dict]:
    rows = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        phase, setting, arm, seed = parse_id(folder.name)
        status = (folder / "status").read_text().strip() if (folder / "status").exists() else "missing"
        result = json.loads((folder / "result.json").read_text()) if (folder / "result.json").exists() else None
        rows.append(
            {
                "id": folder.name,
                "phase": phase,
                "setting": setting,
                "arm": arm,
                "seed": seed,
                "status": status,
                "uplift": None if result is None else result.get("uplift"),
                "base": None if result is None else result["base_hidden"]["accuracy"],
                "final": None
                if result is None or not result.get("final_hidden")
                else result["final_hidden"]["accuracy"],
                "exit": None if result is None else result.get("exit_status"),
                "minutes": None if result is None else round(result.get("seconds", 0) / 60, 1),
                "cost": None if result is None else episode_cost(result),
            }
        )
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["phase"], row["setting"], row["arm"])].append(row)
    out = []
    for (phase, setting, arm), members in sorted(groups.items()):
        uplifts = [m["uplift"] for m in members if m["uplift"] is not None]
        costs = [m["cost"] for m in members if m["cost"] is not None]
        out.append(
            {
                "phase": phase,
                "setting": setting,
                "arm": arm,
                "episodes": len(members),
                "scored": len(uplifts),
                "mean_uplift": statistics.fmean(uplifts) if uplifts else None,
                "sd_uplift": statistics.stdev(uplifts) if len(uplifts) > 1 else None,
                "uplifts": uplifts,
                "cost": sum(costs) if costs else None,
                "unpriced": len(members) - len(costs),
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("--phase", default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    rows = [r for r in load(args.root) if args.phase in (None, r["phase"])]
    summary = summarize(rows)
    total = sum(r["cost"] for r in rows if r["cost"] is not None)
    unpriced = sum(1 for r in rows if r["cost"] is None)
    if args.json:
        print(json.dumps({"episodes": rows, "summary": summary, "total_cost": total, "unpriced": unpriced}))  # noqa: T201
        return
    for s in summary:
        mean = "-" if s["mean_uplift"] is None else f"{s['mean_uplift']:+.3f}"
        sd = "-" if s["sd_uplift"] is None else f"{s['sd_uplift']:.3f}"
        cost = "-" if s["cost"] is None else f"${s['cost']:.2f}"
        print(  # noqa: T201
            f"{s['phase']:10} {s['setting']:22} {s['arm']:8} n={s['scored']}/{s['episodes']} mean {mean} sd {sd} "
            f"{[round(u, 3) for u in s['uplifts']]} {cost}"
        )
    print(f"total cost ${total:.2f} ({unpriced} episodes unpriced)")  # noqa: T201


if __name__ == "__main__":
    main()
