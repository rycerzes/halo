"""General-capability check: one served model on four areas the judges name (instruction following, general
knowledge, math, tool use), so base Lightning and our checkpoint can be compared item by item.

    python general_check.py run --base-url http://127.0.0.1:8000/v1 --model lightning --out DIR [--limit N]
    python general_check.py compare BASE_DIR CANDIDATE_DIR

Areas and scorers:
- ifeval: google/IFEval (541), scored with lm-eval's IFEval checker (strict prompt and instruction level).
- mmlu_pro: TIGER-Lab/MMLU-Pro test, 72 per category (14 categories, 1,008), fixed seed; answer letter from
  "the answer is (X)", else the last standalone letter.
- gsm8k: openai/gsm8k main test (1,319); the number after the last "####", else the last number.
- bfcl: BFCL v4 non-live simple_python, multiple, parallel, parallel_multiple (from the bfcl-eval package, 1,000),
  sent through the chat API's `tools`, scored with bfcl-eval's AST checker.

Every request: temperature 1.0, top_p 0.95 (Lightning's recommended settings), no stop strings, `max_tokens` cap; the
reasoning arrives separately (vLLM `--reasoning-parser nemotron_v3`), and only the content is scored. One sample per
item. Each reply is appended to DIR/<area>.jsonl as it lands, so a rerun skips finished items.
"""

# ruff: noqa: PLC0415, T201  (deps load lazily: `compare` runs without them; a CLI prints its report)

import argparse
import asyncio
import json
import random
import re
import sys
import time
from pathlib import Path

SEED = 1234
TEMPERATURE = 1.0
TOP_P = 0.95


# ---------------------------------------------------------------- items


def items_ifeval():
    from datasets import load_dataset

    for d in load_dataset("google/IFEval", split="train"):
        yield {"id": f"ifeval-{d['key']}", "messages": [{"role": "user", "content": d["prompt"]}], "doc": d}


def items_gsm8k():
    from datasets import load_dataset

    for i, d in enumerate(load_dataset("openai/gsm8k", "main", split="test")):
        q = d["question"] + "\nSolve the problem. Put the final numeric answer on its own line after '####'."
        gold = d["answer"].split("####")[-1].strip().replace(",", "")
        yield {"id": f"gsm8k-{i}", "messages": [{"role": "user", "content": q}], "gold": gold}


LETTERS = "ABCDEFGHIJ"


def items_mmlu_pro(per_category=72):
    from datasets import load_dataset

    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    by_cat = {}
    for d in ds:
        by_cat.setdefault(d["category"], []).append(d)
    rng = random.Random(SEED)
    for cat in sorted(by_cat):
        for d in rng.sample(by_cat[cat], min(per_category, len(by_cat[cat]))):
            opts = "\n".join(f"({LETTERS[j]}) {o}" for j, o in enumerate(d["options"]))
            q = (
                f"The following is a multiple choice question about {cat}.\n\n{d['question']}\n\n{opts}\n\n"
                'Answer with the letter of the correct option. End your reply with "The answer is (X)".'
            )
            yield {
                "id": f"mmlu_pro-{d['question_id']}",
                "messages": [{"role": "user", "content": q}],
                "gold": d["answer"],
                "category": cat,
            }


BFCL_CATS = ["simple_python", "multiple", "parallel", "parallel_multiple"]


def items_bfcl():
    import bfcl_eval
    from bfcl_eval.constants.enums import ModelStyle
    from bfcl_eval.constants.type_mappings import GORILLA_TO_OPENAPI
    from bfcl_eval.model_handler.utils import convert_to_tool

    data = Path(bfcl_eval.__file__).parent / "data"
    for cat in BFCL_CATS:
        answers = {
            r["id"]: r["ground_truth"]
            for r in map(json.loads, (data / "possible_answer" / f"BFCL_v4_{cat}.json").read_text().splitlines())
        }
        for e in map(json.loads, (data / f"BFCL_v4_{cat}.json").read_text().splitlines()):
            tools = convert_to_tool(e["function"], GORILLA_TO_OPENAPI, ModelStyle.OPENAI_COMPLETIONS)
            yield {
                "id": f"bfcl-{e['id']}",
                "messages": e["question"][0],
                "tools": [{"type": "function", "function": t} for t in tools]
                if tools and "function" not in tools[0]
                else tools,
                "functions": e["function"],
                "gold": answers[e["id"]],
                "category": cat,
            }


def items_procexec(per_state=8):
    """The procedure-execution check's launch states (notes `measurements/proc-collect.md`): PROCEXEC_STATES is a
    states.jsonl ({state, setting, prompt}); 8 replies each. Graded off the job by exec_grade_short.py (notes repo)."""
    import os

    for line in Path(os.environ["PROCEXEC_STATES"]).read_text().splitlines():
        if line.strip():
            s = json.loads(line)
            for k in range(per_state):
                yield {"id": f"procexec-{s['state']}#{k}", "messages": s["prompt"], "state": s["state"]}


def items_bfcl_prompt():
    """The same BFCL items in prompt mode: no `tools`; bfcl-eval's own system prompt lists the functions and asks for
    calls as Python-style text, `[func(a=1), ...]`. Separates the model's choice of calls from its native call format."""
    import copy

    from bfcl_eval.model_handler.utils import system_prompt_pre_processing_chat_model

    for it in items_bfcl():
        raw_id = it["id"][len("bfcl-") :]
        msgs = system_prompt_pre_processing_chat_model(copy.deepcopy(it["messages"]), it["functions"], raw_id)
        yield {**{k: v for k, v in it.items() if k != "tools"}, "id": f"bfclp-{raw_id}", "messages": msgs}


XLAM_TYPES = {
    "str": "string",
    "int": "integer",
    "float": "number",
    "bool": "boolean",
    "list": "array",
    "dict": "object",
}


def _xlam_tool(tool):
    props, required = {}, []
    for name, spec in (tool.get("parameters") or {}).items():
        raw = str(spec.get("type", "str"))
        base = raw.split(",")[0].strip().lower()
        base = "list" if base.startswith(("list", "tuple", "set")) else "dict" if base.startswith("dict") else base
        props[name] = {"type": XLAM_TYPES.get(base, "string"), "description": spec.get("description", "")}
        if "default" in spec and spec["default"] not in (None, ""):
            props[name]["description"] += f" Default: {spec['default']}."
        if "optional" not in raw.lower() and "default" not in spec:
            required.append(name)
    fn = {
        "name": tool["name"],
        "description": tool.get("description", ""),
        "parameters": {"type": "object", "properties": props},
    }
    if required:
        fn["parameters"]["required"] = required
    return {"type": "function", "function": fn}


def items_xlam(per_count=(900, 900, 400, 200)):
    """Salesforce/xlam-function-calling-60k (gated, CC-BY-4.0): base Lightning's correct native tool calls become SFT
    rows. Drawn by the number of reference calls (1, 2, 3, 4+), with a fixed seed; reasoning kept for the rows."""
    from huggingface_hub import hf_hub_download

    rows = json.loads(
        Path(
            hf_hub_download(
                "Salesforce/xlam-function-calling-60k", "xlam_function_calling_60k.json", repo_type="dataset"
            )
        ).read_text()
    )
    by_n = {}
    for r in rows:
        by_n.setdefault(min(len(json.loads(r["answers"])), 4), []).append(r)
    rng = random.Random(SEED)
    for n, want in zip((1, 2, 3, 4), per_count, strict=True):
        for r in rng.sample(by_n[n], min(want, len(by_n[n]))):
            yield {
                "id": f"xlam-{r['id']}",
                "messages": [{"role": "user", "content": r["query"]}],
                "tools": [_xlam_tool(x) for x in json.loads(r["tools"])],
                "gold": json.loads(r["answers"]),
                "keep_reasoning": True,
            }


AREAS = {
    "ifeval": items_ifeval,
    "mmlu_pro": items_mmlu_pro,
    "gsm8k": items_gsm8k,
    "bfcl": items_bfcl,
    "bfcl_prompt": items_bfcl_prompt,
    "procexec": items_procexec,
    "xlam": items_xlam,
}


# ---------------------------------------------------------------- scoring


def score_ifeval(item, rec):
    from lm_eval.tasks.ifeval.utils import process_results

    r = process_results(item["doc"], [rec["content"] or ""])
    return {"score": float(r["prompt_level_strict_acc"]), "inst": r["inst_level_strict_acc"]}


NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _num(s):
    try:
        return float(s.replace(",", "").rstrip("."))
    except ValueError:
        return None


def score_gsm8k(item, rec):
    text = rec["content"] or ""
    tail = text.split("####")[-1] if "####" in text else text
    found = NUM.findall(tail)
    pred = found[0] if "####" in text and found else (found[-1] if found else None)
    ok = pred is not None and _num(pred) is not None and abs(_num(pred) - float(item["gold"])) < 1e-6
    return {"score": float(ok), "pred": pred}


ANS = re.compile(r"answer is \(?([A-J])\)?", re.I)


def score_mmlu_pro(item, rec):
    text = rec["content"] or ""
    m = ANS.findall(text)
    pred = m[-1].upper() if m else (re.findall(r"\b([A-J])\b", text) or [None])[-1]
    return {"score": float(pred == item["gold"]), "pred": pred}


def score_bfcl(item, rec):
    from bfcl_eval.constants.enums import Language
    from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker

    calls = []
    for c in rec.get("tool_calls") or []:
        try:
            calls.append({c["name"]: json.loads(c["arguments"] or "{}")})
        except json.JSONDecodeError:
            return {"score": 0.0, "error": "arguments not JSON"}
    if not calls:
        return {"score": 0.0, "error": "no tool call"}
    r = ast_checker(item["functions"], calls, item["gold"], Language.PYTHON, item["category"], "gpt-4o-2024-11-20-FC")
    return {"score": float(r["valid"]), "error": None if r["valid"] else r.get("error_type")}


def score_procexec(item, rec):
    return {"score": 0.0, "state": item["state"]}  # graded off the job by running the reply


def score_bfcl_prompt(item, rec):
    from bfcl_eval.constants.enums import Language, ReturnFormat
    from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker
    from bfcl_eval.model_handler.utils import default_decode_ast_prompting

    try:
        calls = default_decode_ast_prompting(rec["content"] or "", ReturnFormat.PYTHON)
    except Exception:  # noqa: BLE001  (unparsable text is a miss, as in bfcl-eval)
        return {"score": 0.0, "error": "unparsable"}
    if not calls:
        return {"score": 0.0, "error": "no call"}
    r = ast_checker(item["functions"], calls, item["gold"], Language.PYTHON, item["category"], "gpt-4o-2024-11-20")
    return {"score": float(r["valid"]), "error": None if r["valid"] else r.get("error_type"), "n_got": len(calls)}


def _norm(v):
    if isinstance(v, str):
        return v.strip()
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, list):
        return [_norm(x) for x in v]
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in v.items()}
    return v


def score_xlam(item, rec):
    """1 when the reply's calls equal the reference calls as a multiset (names, and arguments after stripping strings
    and reading numbers as floats), else 0."""
    try:
        got = [
            (c["name"], json.dumps(_norm(json.loads(c["arguments"] or "{}")), sort_keys=True))
            for c in rec.get("tool_calls") or []
        ]
    except json.JSONDecodeError:
        return {"score": 0.0, "error": "arguments not JSON"}
    want = [(c["name"], json.dumps(_norm(c["arguments"]), sort_keys=True)) for c in item["gold"]]
    return {"score": float(sorted(got) == sorted(want)), "n_gold": len(want), "n_got": len(got)}


SCORERS = {
    "ifeval": score_ifeval,
    "mmlu_pro": score_mmlu_pro,
    "gsm8k": score_gsm8k,
    "bfcl": score_bfcl,
    "bfcl_prompt": score_bfcl_prompt,
    "procexec": score_procexec,
    "xlam": score_xlam,
}


# ---------------------------------------------------------------- run


async def ask(client, model, item, max_tokens, sem):
    kw = {"tools": item["tools"], "tool_choice": "auto"} if item.get("tools") else {}
    async with sem:
        t0 = time.time()
        for attempt in range(4):
            try:
                r = await client.chat.completions.create(
                    model=model,
                    messages=item["messages"],
                    temperature=TEMPERATURE,
                    top_p=TOP_P,
                    max_tokens=max_tokens,
                    **kw,
                )
                break
            except Exception as e:  # noqa: BLE001  (retry transport errors, record the last)
                err = repr(e)[:300]
                await asyncio.sleep(5 * (attempt + 1))
        else:
            return {"id": item["id"], "error": err, "content": None, "seconds": time.time() - t0}
    ch = r.choices[0]
    msg = ch.message
    reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or ""
    return {
        "id": item["id"],
        "content": msg.content,
        **({"reasoning": reasoning} if item.get("keep_reasoning") else {}),
        "reasoning_chars": len(reasoning),
        "tool_calls": [{"name": t.function.name, "arguments": t.function.arguments} for t in (msg.tool_calls or [])],
        "finish_reason": ch.finish_reason,
        "completion_tokens": r.usage.completion_tokens if r.usage else None,
        "seconds": round(time.time() - t0, 1),
    }


async def run_area(area, args, client):
    out = Path(args.out) / f"{area}.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(line)["id"] for line in out.read_text().splitlines() if line.strip()}
    items = list(AREAS[area]())
    if args.limit:
        rng = random.Random(SEED)
        items = rng.sample(items, min(args.limit, len(items)))
    todo = [it for it in items if it["id"] not in done]
    print(f"[{area}] {len(items)} items, {len(todo)} to do", flush=True)
    sem = asyncio.Semaphore(args.concurrency)
    t0 = time.time()
    n = failed = 0
    with out.open("a") as f:
        for coro in asyncio.as_completed([ask(client, args.model, it, args.max_tokens, sem) for it in todo]):
            rec = await coro
            item = next(it for it in todo if it["id"] == rec["id"])
            if rec.get("error"):
                failed += 1  # not saved: a rerun retries it
                print(f"[{area}] request failed: {rec['error']}", flush=True)
                continue
            rec.update(SCORERS[area](item, rec))
            for k in ("category",):
                if k in item:
                    rec[k] = item[k]
            f.write(json.dumps(rec) + "\n")
            f.flush()
            n += 1
            if n % 50 == 0:
                print(f"[{area}] {n}/{len(todo)} in {time.time() - t0:.0f}s", flush=True)
    print(f"[{area}] done in {time.time() - t0:.0f}s, {failed} failed requests", flush=True)


def cmd_run(args):
    from openai import AsyncOpenAI

    Path(args.out).mkdir(parents=True, exist_ok=True)
    client = AsyncOpenAI(base_url=args.base_url, api_key=args.api_key, timeout=3600, max_retries=0)
    for area in args.areas:
        try:
            asyncio.run(run_area(area, args, client))
        except Exception as e:  # noqa: BLE001  (one area failing must not stop the others)
            print(f"[{area}] FAILED: {e!r}", flush=True)
    print(json.dumps(summarize(Path(args.out)), indent=1))


# ---------------------------------------------------------------- report


def load(d, area):
    p = Path(d) / f"{area}.jsonl"
    if not p.exists():
        return {}
    return {r["id"]: r for r in (json.loads(x) for x in p.read_text().splitlines() if x.strip())}


def summarize(d):
    s = {}
    for area in AREAS:
        if area in ("procexec", "xlam"):
            continue
        rs = list(load(d, area).values())
        if not rs:
            continue
        s[area] = {
            "n": len(rs),
            "accuracy": round(sum(r["score"] for r in rs) / len(rs), 4),
            "truncated": sum(r.get("finish_reason") == "length" for r in rs),
            "median_completion_tokens": sorted(r.get("completion_tokens") or 0 for r in rs)[len(rs) // 2],
        }
        if area == "ifeval":
            inst = [x for r in rs for x in (r.get("inst") or [])]
            s[area]["inst_level_strict"] = round(sum(inst) / max(1, len(inst)), 4)
    return s


def cmd_compare(args):
    rng = random.Random(SEED)
    report = {}
    for area in [a for a in AREAS if a not in ("procexec", "xlam")]:
        a, b = load(args.base, area), load(args.candidate, area)
        ids = sorted(set(a) & set(b))
        if not ids:
            continue
        diffs = [b[i]["score"] - a[i]["score"] for i in ids]
        mean = sum(diffs) / len(diffs)
        boots = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(10000))
        report[area] = {
            "pairs": len(ids),
            "base": round(sum(a[i]["score"] for i in ids) / len(ids), 4),
            "candidate": round(sum(b[i]["score"] for i in ids) / len(ids), 4),
            "diff_points": round(100 * mean, 2),
            "ci95_points": [round(100 * boots[249], 2), round(100 * boots[9749], 2)],
            "better": sum(x > 0 for x in diffs),
            "worse": sum(x < 0 for x in diffs),
            "pass_no_drop_over_2_points": mean >= -0.02,
        }
    print(json.dumps(report, indent=1))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--base-url", required=True)
    r.add_argument("--api-key", default="EMPTY")
    r.add_argument("--model", default="lightning")
    r.add_argument("--out", required=True)
    r.add_argument(
        "--areas", nargs="+", default=[a for a in AREAS if a not in ("procexec", "xlam")], choices=list(AREAS)
    )
    r.add_argument("--limit", type=int, default=0, help="items per area (pilot); 0 = all")
    r.add_argument("--concurrency", type=int, default=128)
    r.add_argument("--max-tokens", type=int, default=16384)
    c = sub.add_parser("compare")
    c.add_argument("base")
    c.add_argument("candidate")
    a = p.parse_args()
    if a.cmd == "run":
        cmd_run(a)
    else:
        cmd_compare(a)


if __name__ == "__main__":
    sys.exit(main())
