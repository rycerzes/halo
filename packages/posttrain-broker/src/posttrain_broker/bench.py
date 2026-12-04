"""Measure the inner RL service: base accuracy per task, step time with N concurrent runs, checkpoint round trip.

Prints one `BENCH {json}` line per result, so a job's log is the report.
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

import tinker

from posttrain_broker.inner_run import InnerRun, evaluate_sampler
from posttrain_broker.tasks import TASKS
from posttrain_broker.tools import RunConfig


def _emit(kind: str, **fields) -> None:
    print("BENCH " + json.dumps({"kind": kind, **fields}), flush=True)  # noqa: T201


def _run_one(service, args, index: int) -> None:
    run = InnerRun(service, args.base_model, TASKS[args.task], RunConfig(learning_rate=args.learning_rate), seed=index)
    for _ in range(args.steps):
        _emit("step", run=index, **asdict(run.train_step()))
    if index == 0:
        started = time.monotonic()
        path = run.save("bench-final")
        saved = time.monotonic()
        run.load(path)
        _emit("checkpoint", save_s=saved - started, load_s=time.monotonic() - saved, path=path)
        _emit("eval_after", run=index, **asdict(run.evaluate("dev", args.eval_items, seed=0)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:10610")
    parser.add_argument("--api-key", required=True)
    parser.add_argument("--base-model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--task", default="string_transform", choices=sorted(TASKS))
    parser.add_argument("--runs", type=int, default=1, help="concurrent inner runs on the same server")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--eval-items", type=int, default=100)
    args = parser.parse_args()

    service = tinker.ServiceClient(base_url=args.base_url, api_key=args.api_key)
    base = service.create_sampling_client(base_model=args.base_model)
    tokenizer = base.get_tokenizer()
    for task_id, task in sorted(TASKS.items()):
        started = time.monotonic()
        result = evaluate_sampler(base, tokenizer, task, "dev", args.eval_items, seed=0, max_tokens=256)
        _emit("base_eval", task=task_id, seconds=time.monotonic() - started, **asdict(result))

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.runs) as pool:
        for future in [pool.submit(_run_one, service, args, i) for i in range(args.runs)]:
            future.result()
    _emit("total", runs=args.runs, steps=args.steps, seconds=time.monotonic() - started)


if __name__ == "__main__":
    main()
