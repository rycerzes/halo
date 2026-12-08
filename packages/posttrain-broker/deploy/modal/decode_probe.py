"""How fast the policy's vLLM decodes and prefills, at a few concurrencies: handoff task 3 (BF16 vs NVFP4 Lightning).

    python3 decode_probe.py [--url http://127.0.0.1:8000/v1] [--model lightning] [--label bf16]

Standard library only, so it runs in the vLLM image as is. Two shapes:
- decode: a short prompt and exactly --decode-tokens new tokens (`ignore_eos`), at each of --concurrency;
- prefill: about --prefill-tokens of prompt and 64 new tokens, at the highest concurrency, the agent-like case (the
  Dec 6 serve check had a median prompt of 17k tokens).
Every prompt starts with its own number, so no request reuses another's prefix cache. Prints one JSON line per shape
and concurrency: tokens, wall seconds, output and prompt tokens/s over the wall, median and minimum per-request output
tokens/s (prefill included, so the prefill shape's are low by design).
"""

import argparse
import json
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

FILLER = "The quick brown fox jumps over the lazy dog while the sandbox counts its files. "  # about 17 tokens


def complete(url: str, model: str, prompt: str, max_tokens: int, timeout: float) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 1.0,
        "ignore_eos": True,
    }
    request = urllib.request.Request(
        f"{url}/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    start = time.monotonic()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        usage = json.load(response)["usage"]
    return {"seconds": time.monotonic() - start, "prompt": usage["prompt_tokens"], "out": usage["completion_tokens"]}


def shape(args, name: str, concurrency: int, prompt_tokens: int, max_tokens: int) -> dict:
    repeats = max(1, prompt_tokens // 17)

    def one(i: int) -> dict:
        prompt = f"Request {i}. " + FILLER * repeats + "Now write a long story about it."
        return complete(args.url, args.model, prompt, max_tokens, args.timeout)

    start = time.monotonic()
    with ThreadPoolExecutor(concurrency) as pool:
        rows = list(pool.map(one, range(concurrency)))
    wall = time.monotonic() - start
    rates = [r["out"] / r["seconds"] for r in rows]
    return {
        "probe": "decode",
        "label": args.label,
        "shape": name,
        "concurrency": concurrency,
        "prompt_tokens": round(statistics.median(r["prompt"] for r in rows)),
        "out_tokens": sum(r["out"] for r in rows),
        "wall_s": round(wall, 2),
        "aggregate_tok_s": round(sum(r["out"] for r in rows) / wall, 1),
        "prompt_tok_s": round(sum(r["prompt"] for r in rows) / wall, 1),
        "median_request_tok_s": round(statistics.median(rates), 1),
        "min_request_tok_s": round(min(rates), 1),
        "median_latency_s": round(statistics.median(r["seconds"] for r in rows), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="lightning")
    parser.add_argument("--label", default="")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32])
    parser.add_argument("--decode-tokens", type=int, default=1024)
    parser.add_argument("--prefill-tokens", type=int, default=16000)
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    shape(args, "warmup", 1, 32, 16)
    for concurrency in args.concurrency:
        print(json.dumps(shape(args, "decode", concurrency, 32, args.decode_tokens)), flush=True)  # noqa: T201
    print(json.dumps(shape(args, "prefill", max(args.concurrency), args.prefill_tokens, 64)), flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
