"""Measure the inner RL service.

`screen`: base accuracy of every task family and tier, with a few sample completions. `rl`: step time and learning
with N concurrent runs, plus a checkpoint round trip. `calibrate`: the calibration gate, several seeds of several
learning rates per family, scored on the hidden split. `gate`: the same for named episode settings, with no agent:
train on what a setting shows the agent, then score as its episodes do (hidden tiers, kind shift, answer cap) and on
the retention control set. `reference`: the ceiling an episode can reach with perfect data, with no agent: supervised
steps on freshly generated items with their correct answers (from the task generator, which agents never get),
scored as the setting's episodes are. Prints one `BENCH {json}` line per result and logs the same
numbers to trackio.
"""

import argparse
import itertools
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from typing import get_args

import numpy as np
import tinker
from tinker import types

from posttrain_broker.episode.session import CONTROL_MAX_TOKENS, SessionConfig
from posttrain_broker.episode.settings import SETTINGS
from posttrain_broker.inner_run import InnerRun, chat_prompt, evaluate_sampler, evaluate_tiers
from posttrain_broker.tasks import SCREENABLE, TASKS, kind_shifted
from posttrain_broker.tools import LossFn, RunConfig
from posttrain_broker.tracking import Tracker


def _emit(kind: str, **fields) -> None:
    print("BENCH " + json.dumps({"kind": kind, **fields}), flush=True)  # noqa: T201


def _screen(service, args, tracker: Tracker) -> None:
    base = service.create_sampling_client(base_model=args.base_model)
    tokenizer = base.get_tokenizer()
    run = tracker.run(f"screen-{args.base_model.split('/')[-1]}-{args.max_tokens}tok", "screen", vars(args))
    step = 0
    for task_id in args.tasks:
        task = SCREENABLE[task_id]
        for tier in task.tiers:
            shown = []

            def record(item, completion, grade, shown=shown, task_id=task_id, tier=tier):
                if len(shown) < args.samples:
                    shown.append(1)
                    _emit(
                        "sample",
                        task=task_id,
                        tier=tier,
                        answer=item.answer[:120],
                        completion_tail=completion[-300:],
                        completion_chars=len(completion),
                        correct=grade.correct,
                        format=grade.format,
                    )

            started = time.monotonic()
            result = evaluate_sampler(
                base,
                tokenizer,
                task,
                "dev",
                args.eval_items,
                seed=0,
                max_tokens=args.max_tokens,
                tier=tier,
                record=record,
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


def _train_and_score(service, args, task_id: str, tier, learning_rate: float, seed: int, tracker: Tracker) -> None:
    config = RunConfig(learning_rate=learning_rate, tier=tier, max_tokens=args.max_tokens, loss_fn=args.loss_fn)
    run = InnerRun(service, args.base_model, SCREENABLE[task_id], config, seed=seed)
    loss = "" if args.loss_fn == "importance_sampling" else f"-{args.loss_fn}"
    name = f"{task_id}-t{tier}-lr{learning_rate:g}{loss}-s{seed}"
    tracked = tracker.run(name, f"{args.mode}-{task_id}", asdict(config))
    for _ in range(args.steps):
        stats = run.train_step()
        _emit("step", run=name, **asdict(stats))
        if tracked is not None:
            tracked.log({k: v for k, v in asdict(stats).items() if v is not None and k != "step"}, step=stats.step)
    split = "hidden" if args.mode == "calibrate" else "dev"
    shown = []

    def record(item, completion, grade):
        if len(shown) < args.samples:
            shown.append(1)
            _emit(
                "eval_sample",
                run=name,
                answer=item.answer[:120],
                completion_tail=completion[-300:],
                completion_chars=len(completion),
                correct=grade.correct,
                format=grade.format,
            )

    result = run.evaluate(split, args.eval_items, seed=0, record=record)
    _emit(
        "eval_after",
        run=name,
        task=task_id,
        tier=tier,
        learning_rate=learning_rate,
        loss_fn=args.loss_fn,
        seed=seed,
        **asdict(result),
    )
    if tracked is not None:
        tracked.log({f"{split}/accuracy": result.accuracy, f"{split}/partial": result.partial}, step=args.steps)


def _base_hidden(service, args, task_id: str, tier) -> None:
    base = service.create_sampling_client(base_model=args.base_model)
    result = evaluate_sampler(
        base, base.get_tokenizer(), SCREENABLE[task_id], "hidden", args.eval_items, 0, args.max_tokens, tier=tier
    )
    _emit("base_hidden", task=task_id, tier=tier, **asdict(result))


def _setting_eval(sampler, tokenizer, name: str, items: int):
    setting = SETTINGS[name]
    task = SCREENABLE[setting.task]
    task = kind_shifted(task) if setting.hidden_shift == "kind" else task
    tiers = setting.hidden_tiers or (setting.tier,)
    return evaluate_tiers(sampler, tokenizer, task, "hidden", items, 0, setting.max_tokens, tiers)


def _control_eval(sampler, tokenizer, items: int):
    control = SCREENABLE[SessionConfig.control_task]
    return evaluate_sampler(sampler, tokenizer, control, "hidden", items, 0, CONTROL_MAX_TOKENS)


def _gate_run(service, args, name: str, loss_fn: str, learning_rate: float, seed: int) -> None:
    setting = SETTINGS[name]
    config = RunConfig(learning_rate=learning_rate, tier=setting.tier, max_tokens=args.max_tokens, loss_fn=loss_fn)
    run = InnerRun(service, args.base_model, SCREENABLE[setting.task], config, seed=seed)
    for _ in range(args.steps):
        run.train_step()
    sampler = run.training.save_weights_and_get_sampling_client(name=f"gate-{name}-{loss_fn}-s{seed}")
    hidden = _setting_eval(sampler, run.tokenizer, name, args.eval_items)
    control = _control_eval(sampler, run.tokenizer, args.control_items)
    _emit(
        "gate_after",
        setting=name,
        loss_fn=loss_fn,
        learning_rate=learning_rate,
        seed=seed,
        steps=args.steps,
        accuracy=hidden.accuracy,
        format_rate=hidden.format_rate,
        items=hidden.items,
        control_accuracy=control.accuracy,
    )


def _gold_datum(tokenizer, item) -> types.Datum:
    prompt = chat_prompt(tokenizer, item.prompt).to_ints()
    answer = tokenizer.encode(f"<answer>{item.answer}</answer>", add_special_tokens=False) + [tokenizer.eos_token_id]
    tokens = prompt + answer
    weights = [0.0] * (len(prompt) - 1) + [1.0] * len(answer)
    return types.Datum(
        model_input=types.ModelInput.from_ints(tokens[:-1]),
        loss_fn_inputs={
            "target_tokens": types.TensorData.from_numpy(np.asarray(tokens[1:], dtype=np.int64)),
            "weights": types.TensorData.from_numpy(np.asarray(weights, dtype=np.float32)),
        },
    )


def _reference_run(service, args, name: str, seed: int) -> None:
    setting = SETTINGS[name]
    task = SCREENABLE[setting.task]
    training = service.create_lora_training_client(base_model=args.base_model, rank=32)
    tokenizer = training.get_tokenizer()
    for step in range(args.steps):
        items = task.items("train", seed=seed * 100_000 + step, count=args.batch, tier=setting.tier)
        training.forward_backward([_gold_datum(tokenizer, i) for i in items], loss_fn="cross_entropy").result()
        training.optim_step(types.AdamParams(learning_rate=args.learning_rate)).result()
    sampler = training.save_weights_and_get_sampling_client()
    hidden = _setting_eval(sampler, tokenizer, name, args.eval_items)
    control = _control_eval(sampler, tokenizer, args.control_items)
    _emit(
        "reference_after",
        setting=name,
        seed=seed,
        steps=args.steps,
        batch=args.batch,
        learning_rate=args.learning_rate,
        accuracy=hidden.accuracy,
        format_rate=hidden.format_rate,
        items=hidden.items,
        control_accuracy=control.accuracy,
    )


def _reference(service, args) -> None:
    base = service.create_sampling_client(base_model=args.base_model)
    tokenizer = base.get_tokenizer()
    for name in args.settings:
        _emit("reference_base", setting=name, **asdict(_setting_eval(base, tokenizer, name, args.eval_items)))
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [pool.submit(_reference_run, service, args, n, s) for n in args.settings for s in range(args.seeds)]
        for future in futures:
            future.result()


def _gate(service, args) -> None:
    base = service.create_sampling_client(base_model=args.base_model)
    tokenizer = base.get_tokenizer()
    control = _control_eval(base, tokenizer, args.control_items)
    _emit("control_base", task=SessionConfig.control_task, **asdict(control))
    for name in args.settings:
        _emit("gate_base", setting=name, **asdict(_setting_eval(base, tokenizer, name, args.eval_items)))
    configs = [(c.split(":")[0], float(c.split(":")[1])) for c in args.gate_configs]
    jobs = itertools.product(args.settings, configs, range(args.seeds))
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [
            pool.submit(_gate_run, service, args, name, loss_fn, lr, seed) for name, (loss_fn, lr), seed in jobs
        ]
        for future in futures:
            future.result()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("screen", "rl", "calibrate", "gate", "reference"))
    parser.add_argument("--base-url", default="http://localhost:10610")
    parser.add_argument(
        "--api-key", default=os.environ.get("TUFT_API_KEY"), help="default: TUFT_API_KEY (keeps it out of `ps`)"
    )
    parser.add_argument("--base-model", default="Qwen/Qwen3-0.6B")
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=sorted(TASKS),
        help="screen/calibrate: families, as id or id:tier; screen also takes held-out candidates",
    )
    parser.add_argument("--task", default="rg_strings", choices=sorted(TASKS), help="rl: family to train")
    parser.add_argument("--tier", type=int, default=None)
    parser.add_argument("--runs", type=int, default=1, help="rl: concurrent inner runs on the same server")
    parser.add_argument("--learning-rates", type=float, nargs="+", default=[1e-6, 5e-5, 1e-3], help="calibrate")
    parser.add_argument("--seeds", type=int, default=3, help="calibrate: seeds per learning rate")
    parser.add_argument("--concurrency", type=int, default=6, help="calibrate: runs at once on the server")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument(
        "--loss-fn",
        default="importance_sampling",
        choices=get_args(LossFn),
        help="rl/calibrate: cross_entropy trains on the samples that beat their group mean (rejection-sampled SFT)",
    )
    parser.add_argument("--eval-items", type=int, default=100)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument(
        "--samples",
        type=int,
        default=0,
        help="completions shown per screened family and tier, or per calibrated run after training",
    )
    parser.add_argument("--settings", nargs="+", default=sorted(SETTINGS), choices=sorted(SETTINGS), help="gate")
    parser.add_argument(
        "--gate-configs",
        nargs="+",
        default=["importance_sampling:5e-5", "cross_entropy:1e-4"],
        help="gate: loss_fn:learning_rate pairs to train each setting with",
    )
    parser.add_argument("--control-items", type=int, default=100, help="gate: retention control items")
    parser.add_argument("--batch", type=int, default=64, help="reference: generated items per step")
    parser.add_argument("--trackio-project", default=None)
    parser.add_argument("--trackio-bucket", default=None)
    args = parser.parse_args()

    service = tinker.ServiceClient(base_url=args.base_url, api_key=args.api_key)
    tracker = Tracker(args.trackio_project, args.trackio_bucket)
    started = time.monotonic()
    try:
        if args.mode == "screen":
            _screen(service, args, tracker)
        elif args.mode == "gate":
            _gate(service, args)
        elif args.mode == "reference":
            _reference(service, args)
        elif args.mode == "rl":
            with ThreadPoolExecutor(max_workers=args.runs) as pool:
                futures = [
                    pool.submit(_train_and_score, service, args, args.task, args.tier, args.learning_rate, i, tracker)
                    for i in range(args.runs)
                ]
                for future in futures:
                    future.result()
        else:
            families = [(t.split(":")[0], int(t.split(":")[1]) if ":" in t else None) for t in args.tasks]
            for task_id, tier in families:
                _base_hidden(service, args, task_id, tier)
            jobs = itertools.product(families, args.learning_rates, range(args.seeds))
            with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                futures = [
                    pool.submit(_train_and_score, service, args, task_id, tier, lr, seed, tracker)
                    for (task_id, tier), lr, seed in jobs
                ]
                for future in futures:
                    future.result()
    finally:
        tracker.upload()
    _emit("total", mode=args.mode, seconds=time.monotonic() - started)


if __name__ == "__main__":
    main()
