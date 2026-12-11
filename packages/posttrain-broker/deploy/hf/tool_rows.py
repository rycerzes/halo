"""SFT rows from base Lightning's correct native tool calls (general_check.py area `xlam`), to mix into the procedure
rows so the agent keeps the model's tool use (notes `measurements/general-check.md`).

    python tool_rows.py XLAM_JSONL OUT_DIR --rows 776 --test 40

A row is the xLAM prompt, the tool schemas sent with it (`tools`, JSON text) and Lightning's own reply: its reasoning
(`reasoning_content`), its visible text and its calls (`tool_calls`, arguments as JSON text, which Halo parses into the
mapping Lightning's template writes). Only replies whose calls equal the reference are kept. Rows are drawn by the
number of calls: 40% one-call replies (one call when one is asked, against the duplicated calls proc2-sft1 makes) and
60% with 2+ calls (the parallel calls it drops). Writes OUT_DIR/{train,test}.jsonl and summary.json.
"""

# ruff: noqa: T201  (a CLI prints its summary)

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import general_check as gc  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("xlam_jsonl")
    p.add_argument("out_dir")
    p.add_argument("--rows", type=int, default=776)
    p.add_argument("--test", type=int, default=40)
    p.add_argument("--max-reasoning-chars", type=int, default=12000)
    p.add_argument("--single-share", type=float, default=0.4, help="share of rows with one call (the rest have 2+)")
    a = p.parse_args()

    items = {it["id"]: it for it in gc.items_xlam()}
    recs = [json.loads(x) for x in Path(a.xlam_jsonl).read_text().splitlines() if x.strip()]
    kept, why = [], Counter()
    for r in recs:
        if not r.get("score"):
            why["wrong calls"] += 1
        elif r.get("finish_reason") != "tool_calls" and r.get("finish_reason") != "stop":
            why[f"finish {r.get('finish_reason')}"] += 1
        elif len(r.get("reasoning") or "") > a.max_reasoning_chars:
            why["reasoning too long"] += 1
        elif "example_function_name" in json.dumps(r.get("tool_calls")):
            why["template example call"] += 1
        else:
            kept.append(r)
    rng = random.Random(gc.SEED)
    rng.shuffle(kept)
    multi = [r for r in kept if len(r["tool_calls"]) > 1]
    single = [r for r in kept if len(r["tool_calls"]) == 1]
    n = a.rows + a.test
    n_single = min(len(single), round(n * a.single_share))
    chosen = single[:n_single] + multi[: n - n_single]
    rng.shuffle(chosen)

    def row(r):
        it = items[r["id"]]
        reply = {"role": "assistant", "content": (r.get("content") or "").strip()}
        if r.get("reasoning"):
            reply["reasoning_content"] = r["reasoning"]
        reply["tool_calls"] = [
            {"type": "function", "function": {"name": c["name"], "arguments": c["arguments"] or "{}"}}
            for c in r["tool_calls"]
        ]
        return {
            "messages": it["messages"] + [reply],
            "tools": json.dumps(it["tools"]),
            "source": f"lightning-{r['id']}",
        }

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    test, train = chosen[: a.test], chosen[a.test :]
    for name, part in (("train", train), ("test", test)):
        with (out / f"{name}.jsonl").open("w") as f:
            for r in part:
                f.write(json.dumps(row(r)) + "\n")
    summary = {
        "sampled": len(recs),
        "correct": sum(1 for r in recs if r.get("score")),
        "dropped": dict(why),
        "kept": len(kept),
        "train": len(train),
        "test": len(test),
        "calls_per_row": dict(Counter(min(len(r["tool_calls"]), 4) for r in chosen)),
        "correct_by_reference_calls": {
            n: f"{sum(1 for r in recs if r.get('score') and min(r.get('n_gold', 0), 4) == n)}/"
            f"{sum(1 for r in recs if min(r.get('n_gold', 0), 4) == n)}"
            for n in (1, 2, 3, 4)
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
