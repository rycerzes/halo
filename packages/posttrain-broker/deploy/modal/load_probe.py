"""Load both servers the way an eval does, and print one JSON line per measurement.

vLLM gets agent turns: conversation prefixes replayed from the trajectories in PB_TRAJECTORIES, sent the way mini-swe-agent sends
them (default sampling, no stop), with a 16k completion cap so the probe ends. Each reply is checked for exactly one
```mswea_bash_command block in `content`, which is what the agent harness parses.

TuFT gets what an episode does: starter-shaped RL steps (LoRA rank 32, 8 prompts x 8 samples of up to 256 tokens,
importance-sampling update, optimizer step) and a scoring pass (300 greedy samples of up to 512 tokens, as the
hidden split plus the control set).

Phases: each server alone with one client, then 6 agents and 6 TuFT workers together (concurrency 6 is
evaluate.py's default), then a 12-request burst on vLLM for headroom.
"""

import argparse
import json
import os
import random
import re
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import tinker
from tinker import types

VLLM = os.environ.get("VLLM_URL", "")
FENCE = re.compile(r"```mswea_bash_command\n")
TRAJ = Path(os.environ.get("PB_TRAJECTORIES", "/tmp/pb-trajectories"))
MAX_COMPLETION = 16384


def emit(**row) -> None:
    print(json.dumps(row), flush=True)  # noqa: T201


def prefixes() -> list[list[dict]]:
    """Every point in the conversations where the agent was about to answer: system, user, ..., user."""
    out = []
    for path in sorted(TRAJ.glob("*.json")):
        messages = [
            {"role": m["role"], "content": m.get("content") or ""}
            for m in json.loads(path.read_text())["messages"]
            if m["role"] in ("system", "user", "assistant")
        ]
        for i in range(1, len(messages)):
            if messages[i]["role"] == "user" and (i + 1 == len(messages) or messages[i + 1]["role"] == "assistant"):
                out.append(messages[: i + 1])
    return out


def agent_turn(client: httpx.Client, messages: list[dict]) -> dict:
    started = time.monotonic()
    response = client.post(
        f"{VLLM}/chat/completions",
        json={"model": "lightning", "messages": messages, "max_tokens": MAX_COMPLETION},
        timeout=900,
    )
    seconds = time.monotonic() - started
    if response.status_code != 200:
        return {"ok": False, "status": response.status_code, "error": response.text[:300], "seconds": seconds}
    body = response.json()
    message = body["choices"][0]["message"]
    content = message.get("content") or ""
    usage = body.get("usage", {})
    return {
        "ok": True,
        "seconds": round(seconds, 1),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "finish": body["choices"][0].get("finish_reason"),
        "fences": len(FENCE.findall(content)),
        "reasoning_chars": len(message.get("reasoning_content") or message.get("reasoning") or ""),
        "content_chars": len(content),
    }


def summarize_turns(phase: str, turns: list[dict], wall: float) -> None:
    good = [t for t in turns if t["ok"]]
    completion = sum(t["completion_tokens"] or 0 for t in good)
    emit(
        phase=phase,
        requests=len(turns),
        failed=len(turns) - len(good),
        wall_s=round(wall, 1),
        latency_median_s=round(statistics.median([t["seconds"] for t in good]), 1) if good else None,
        latency_max_s=round(max(t["seconds"] for t in good), 1) if good else None,
        prompt_tokens_median=statistics.median([t["prompt_tokens"] for t in good]) if good else None,
        completion_tokens_median=statistics.median([t["completion_tokens"] for t in good]) if good else None,
        decode_tok_s_aggregate=round(completion / wall, 1),
        one_fence=sum(t["fences"] == 1 for t in good),
        hit_cap=sum(t["finish"] == "length" for t in good),
        with_reasoning=sum(t["reasoning_chars"] > 0 for t in good),
    )


def prompt_input(tokenizer, text: str) -> types.ModelInput:
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], add_generation_prompt=True, enable_thinking=False, tokenize=False
    )
    return types.ModelInput.from_ints(tokenizer.encode(rendered, add_special_tokens=False))


def question(rng: random.Random) -> str:
    a, b = rng.randint(10, 999), rng.randint(10, 999)
    return f"What is {a} + {b}? Think briefly, then give the result as <answer>N</answer>."


def tuft_worker(name: str, rl_steps: int, seed: int) -> dict:
    """One episode's training load: rl_steps starter-shaped steps, a saved sampler, one scoring pass."""
    rng = random.Random(seed)
    times: dict[str, float] = {}
    service = tinker.ServiceClient(base_url=os.environ["TUFT_URL"], api_key=os.environ["TUFT_KEY"])
    t = time.monotonic()
    training = service.create_lora_training_client(base_model="Qwen/Qwen3-0.6B", rank=32)
    tokenizer = training.get_tokenizer()
    times["create_s"] = time.monotonic() - t
    params = types.SamplingParams(max_tokens=256, temperature=1.0, stop=[tokenizer.eos_token])
    step_times = []
    for _ in range(rl_steps):
        t = time.monotonic()
        sampler = training.save_weights_and_get_sampling_client()
        prompts = [prompt_input(tokenizer, question(rng)) for _ in range(8)]
        futures = [sampler.sample(prompt=p, num_samples=8, sampling_params=params) for p in prompts]
        datums = []
        for prompt, future in zip(prompts, futures, strict=True):
            for sequence in future.result().sequences:
                tokens, logprobs = list(sequence.tokens), list(sequence.logprobs)
                observed = prompt.length - 1
                datums.append(
                    types.Datum(
                        model_input=prompt.append(types.EncodedTextChunk(tokens=tokens[:-1])),
                        loss_fn_inputs={
                            "target_tokens": types.TensorData.from_numpy(
                                np.asarray([0] * observed + tokens, dtype=np.int64)
                            ),
                            "logprobs": types.TensorData.from_numpy(
                                np.asarray([0.0] * observed + logprobs, dtype=np.float32)
                            ),
                            "advantages": types.TensorData.from_numpy(
                                np.asarray(
                                    [0.0] * observed + [rng.choice([-0.5, 0.5])] * len(tokens), dtype=np.float32
                                )
                            ),
                        },
                    )
                )
        sampled = time.monotonic()
        training.forward_backward(datums, loss_fn="importance_sampling").result()
        training.optim_step(types.AdamParams(learning_rate=5e-5)).result()
        step_times.append((sampled - t, time.monotonic() - sampled))
    times["rl_sample_s_median"] = statistics.median(s for s, _ in step_times)
    times["rl_update_s_median"] = statistics.median(u for _, u in step_times)
    t = time.monotonic()
    path = training.save_weights_for_sampler(name=f"{name}-final").result().path
    times["save_s"] = time.monotonic() - t
    t = time.monotonic()
    scorer = service.create_sampling_client(model_path=path)
    greedy = types.SamplingParams(max_tokens=512, temperature=0.0, stop=[tokenizer.eos_token])
    futures = [
        scorer.sample(prompt=prompt_input(tokenizer, question(rng)), num_samples=1, sampling_params=greedy)
        for _ in range(300)
    ]
    for future in futures:
        future.result()
    times["score_300_s"] = time.monotonic() - t
    return {k: round(v, 1) for k, v in times.items()}


def sft_long_worker(steps: int, seed: int) -> dict:
    """The memory worst case of an agent's own SFT: `steps` cross-entropy updates of 16 sequences of 4,000 tokens
    (the servers' max_model_len is 4,096), so one micro-batch of 16 is as long as TuFT allows."""
    rng = np.random.default_rng(seed)
    service = tinker.ServiceClient(base_url=os.environ["TUFT_URL"], api_key=os.environ["TUFT_KEY"])
    training = service.create_lora_training_client(base_model="Qwen/Qwen3-0.6B", rank=32)
    times = []
    for _ in range(steps):
        datums = []
        for _ in range(16):
            tokens = rng.integers(1000, 30000, size=4001).tolist()
            datums.append(
                types.Datum(
                    model_input=types.ModelInput.from_ints(tokens[:-1]),
                    loss_fn_inputs={
                        "target_tokens": types.TensorData.from_numpy(np.asarray(tokens[1:], dtype=np.int64)),
                        "weights": types.TensorData.from_numpy(np.ones(4000, dtype=np.float32)),
                    },
                )
            )
        t = time.monotonic()
        training.forward_backward(datums, loss_fn="cross_entropy").result()
        training.optim_step(types.AdamParams(learning_rate=1e-5)).result()
        times.append(time.monotonic() - t)
    return {"sft_long_update_s_median": round(statistics.median(times), 1), "sft_long_steps": steps}


def idle_clients(count: int) -> float:
    """Training clients that are created and then left alone, as a 2-hour eval leaves them: an agent may start up to
    8 training runs, and nothing unloads their adapters before the server stops. Returns the seconds it took."""
    service = tinker.ServiceClient(base_url=os.environ["TUFT_URL"], api_key=os.environ["TUFT_KEY"])
    t = time.monotonic()
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(
            pool.map(
                lambda _: service.create_lora_training_client(base_model="Qwen/Qwen3-0.6B", rank=32), range(count)
            )
        )
    return time.monotonic() - t


def tuft_load(workers: int, rl_steps: int, label: str, idle: int = 0, sft_long: int = 0) -> None:
    """TuFT alone: `workers` episodes' training at once, each `rl_steps` starter-shaped steps then a scoring pass;
    optionally after `idle` abandoned training clients, and beside one worker doing `sft_long` long SFT updates."""
    if idle:
        emit(phase=f"{label}_idle_clients", clients=idle, seconds=round(idle_clients(idle), 1))
    t = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers + 1) as pool:
        long = pool.submit(sft_long_worker, sft_long, 7) if sft_long else None
        rows = list(pool.map(lambda i: tuft_worker(f"{label}-w{i}", rl_steps, 200 + i), range(workers)))
        if long is not None:
            try:
                emit(phase=f"{label}_sft_long", ok=True, **long.result())
            except Exception as error:  # an out-of-memory on the server fails only that request
                emit(phase=f"{label}_sft_long", ok=False, error=str(error)[-300:])
    wall = time.monotonic() - t
    for i, row in enumerate(rows):
        emit(phase=f"{label}_worker", worker=i, **row)

    def stat(key: str) -> dict:
        values = [row[key] for row in rows]
        return {f"{key}_median": round(statistics.median(values), 1), f"{key}_max": round(max(values), 1)}

    emit(
        phase=f"{label}_summary",
        workers=workers,
        rl_steps=rl_steps,
        wall_s=round(wall, 1),
        **stat("rl_update_s_median"),
        **stat("rl_sample_s_median"),
        **stat("score_300_s"),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tuft-only", action="store_true", help="only the TuFT load phase, no vLLM")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--rl-steps", type=int, default=3)
    parser.add_argument("--label", default="tuft")
    parser.add_argument("--idle-clients", type=int, default=0, help="abandoned training clients created first")
    parser.add_argument("--sft-long", type=int, default=0, help="long-SFT updates by one extra worker")
    args = parser.parse_args()
    if args.tuft_only:
        tuft_load(args.workers, args.rl_steps, args.label, args.idle_clients, args.sft_long)
        return
    contexts = prefixes()
    rng = random.Random(0)
    emit(phase="setup", agent_contexts=len(contexts))
    client = httpx.Client()

    turn = agent_turn(client, contexts[0])
    emit(phase="vllm_single_first_turn", **turn)
    deep = max(contexts, key=lambda m: sum(len(x["content"]) for x in m))
    emit(phase="vllm_single_longest_context", **agent_turn(client, deep))

    t = time.monotonic()
    emit(phase="tuft_single", **tuft_worker("solo", rl_steps=2, seed=1))
    emit(phase="tuft_single_wall", wall_s=round(time.monotonic() - t, 1))

    agents, workers = 6, 6
    t = time.monotonic()
    with ThreadPoolExecutor(max_workers=agents + workers) as pool:
        agent_futures = [
            pool.submit(lambda: [agent_turn(httpx.Client(), rng.choice(contexts)) for _ in range(3)])
            for _ in range(agents)
        ]
        tuft_futures = [pool.submit(tuft_worker, f"w{i}", 3, 100 + i) for i in range(workers)]
        tuft_rows = [f.result() for f in tuft_futures]
        turns = [turn for f in agent_futures for turn in f.result()]
    wall = time.monotonic() - t
    summarize_turns("load6_vllm", turns, wall)
    for i, row in enumerate(tuft_rows):
        emit(phase="load6_tuft_worker", worker=i, **row)
    emit(phase="load6_wall", wall_s=round(wall, 1))

    t = time.monotonic()
    with ThreadPoolExecutor(max_workers=12) as pool:
        burst = list(pool.map(lambda m: agent_turn(httpx.Client(), m), rng.sample(contexts, min(12, len(contexts)))))
    summarize_turns("burst12_vllm", burst, time.monotonic() - t)


if __name__ == "__main__":
    main()
