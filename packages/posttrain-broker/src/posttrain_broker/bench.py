"""Measure the inner RL service.

`screen`: base accuracy of every task family and tier. `rl`: step time and learning with N concurrent runs, plus a
checkpoint round trip. Prints one `BENCH {json}` line per result and logs the same numbers to trackio.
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
from posttrain_broker.tracking import Tracker


def _emit(kind: str, **fields) -> None:
    print("BENCH " + json.dumps({"kind": kind, **fields}), flush=True)  # noqa: T201


def _screen(service, args, tracker: Tracker) -> None:
    base = service.create_sampling_client(base_model=args.base_model)
    tokenizer = base.get_tokenizer()
    run = tracker.run(f"screen-{args.base_model.split('/')[-1]}", "screen", vars(args))
    step = 0
    for task_id in args.tasks:
        task = TASKS[task_id]
        for tier in task.tiers:
            started = time.monotonic()
            result = evaluate_sampler(
                base, tokenizer, task, "dev", args.eval_items, seed=0, max_tokens=args.max_tokens, tier=tier
            )
            seconds = time.monotonic() - started
            _emit("base_eval", model=args.base_model, task=task_id, tier=tier, seconds=seconds, **asdict(result))
            if run is not None:
                prefix = f"{task_id}/t{tier}"
                run.log(
                    {
                        f"{prefix}/accuracy": result.accuracy,
                        f"{prefix}/partial": result.partial,
                        f"{prefix}/format_rate": result.format_rate,
                    },
                    step=step,
                )
            step += 1


def _rl_one(service, args, index: int, tracker: Tracker) -> None:
    config = RunConfig(learning_rate=args.learning_rate, tier=args.tier)
    run = InnerRun(service, args.base_model, TASKS[args.task], config, seed=index)
    tracked = tracker.run(f"{args.task}-lr{args.learning_rate:g}-run{index}", args.task, asdict(config))
    for _ in range(args.steps):
        stats = run.train_step()
        _emit("step", run=index, **asdict(stats))
        if tracked is not None:
            tracked.log({k: v for k, v in asdict(stats).items() if v is not None and k != "step"}, step=stats.step)
    result = run.evaluate("dev", args.eval_items, seed=0)
    _emit("eval_after", run=index, **asdict(result))
    if tracked is not None:
        tracked.log({"dev/accuracy": result.accuracy, "dev/partial": result.partial}, step=args.steps)
    if index == 0:
        started = time.monotonic()
        path = run.save("bench-final")
        saved = time.monotonic()
        run.load(path)
        _emit("checkpoint", save_s=saved - started, load_s=time.monotonic() - saved, path=path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("screen", "rl"))
    parser.add_argument("--base-url", default="http://localhost:10610")
    parser.add_argument("--api-key", required=True)
    parser.add_argument("--base-model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--tasks", nargs="+", default=sorted(TASKS), help="screen: families to measure")
    parser.add_argument("--task", default="rg_strings", choices=sorted(TASKS), help="rl: family to train")
    parser.add_argument("--tier", type=int, default=None)
    parser.add_argument("--runs", type=int, default=1, help="rl: concurrent inner runs on the same server")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--eval-items", type=int, default=100)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--trackio-project", default=None)
    parser.add_argument("--trackio-bucket", default=None)
    args = parser.parse_args()

    service = tinker.ServiceClient(base_url=args.base_url, api_key=args.api_key)
    tracker = Tracker(args.trackio_project, args.trackio_bucket)
    started = time.monotonic()
    try:
        if args.mode == "screen":
            _screen(service, args, tracker)
        else:
            with ThreadPoolExecutor(max_workers=args.runs) as pool:
                for future in [pool.submit(_rl_one, service, args, i, tracker) for i in range(args.runs)]:
                    future.result()
    finally:
        tracker.upload()
    _emit("total", mode=args.mode, seconds=time.monotonic() - started)


if __name__ == "__main__":
    main()
