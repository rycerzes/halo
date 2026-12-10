"""A fixed training procedure, run as a scripted agent with no LLM: does the procedure itself beat base Lightning?

One LoRA training run with fixed settings, checkpoints at steps 5, 10, 15, 20 and 40, `dev_eval` of each (and of the untrained
adapter, which is the base model), then a submit of the checkpoint with the best net score on dev, or no submit when
none beats the base. Two data arms at the same volume (batch x steps):
- `samples`: draws (with replacement) from the 20 items in samples.jsonl, as Lightning trains;
- `gen`: fresh items from a task-family generator (`procedure_generators.py`, Kimi's own code).
Used by `run.py` as the scripted agents `scripted-proc-samples` and `scripted-proc-gen` (notes repo
`research/unbudgeted/gap/04-procedure-probe.md`).
"""

import json

from posttrain_broker.episode.procedure_generators import GEN_CD, GEN_KK

PROC_PY = r'''"""Fixed procedure: python3 proc.py start | train <step> | finish. State in proc_state.json."""
import json
import os
import random
import subprocess
import sys

import numpy as np
from tinker import types
from tuft import BASE_MODEL, service_client

CFG = json.load(open("proc_config.json"))
STATE = "proc_state.json"


def load():
    return json.load(open(STATE))


def save(state):
    json.dump(state, open(STATE, "w"), indent=1)


def dev_eval(path):
    out = subprocess.run(["dev_eval", path], capture_output=True, text=True, timeout=500)
    text = out.stdout
    if "{" not in text:
        print("dev_eval failed:", out.stderr[-300:], flush=True)
        return None
    report, _ = json.JSONDecoder().raw_decode(text[text.index("{"):])
    return {k: report.get(k) for k in ("accuracy", "control_accuracy", "control_base_accuracy", "format_rate")}


def rows(n, seed):
    if CFG["data"] == "gen":
        import gen
        return gen.generate(n, seed)
    samples = [json.loads(line) for line in open("samples.jsonl")]
    rng = random.Random(seed)
    return [rng.choice(samples) for _ in range(n)]


def datum(tok, row):
    text = tok.apply_chat_template([{"role": "user", "content": row["prompt"]}], add_generation_prompt=True,
                                   enable_thinking=False, tokenize=False)
    prompt = tok.encode(text, add_special_tokens=False)
    answer = tok.encode("<answer>" + row["answer"] + "</answer>", add_special_tokens=False) + [tok.eos_token_id]
    tokens = prompt + answer
    weights = [0.0] * (len(prompt) - 1) + [1.0] * len(answer)
    return types.Datum(model_input=types.ModelInput.from_ints(tokens[:-1]), loss_fn_inputs={
        "target_tokens": types.TensorData.from_numpy(np.asarray(tokens[1:], dtype=np.int64)),
        "weights": types.TensorData.from_numpy(np.asarray(weights, dtype=np.float32))})


def net(ev, base):
    """Dev gain minus the control drop beyond 0.07, NOT capped at 0.25 as the score is: a collapsed checkpoint wins
    only when its dev gain beats the whole drop, since dev gains are noisy (smoke, Dec 10: dev +0.38, hidden +0.26)."""
    drop = ev["control_base_accuracy"] - ev["control_accuracy"]
    return (ev["accuracy"] - base["accuracy"]) - max(0.0, drop - 0.07)


def start():
    service = service_client()
    training = service.create_lora_training_client(base_model=BASE_MODEL, rank=CFG["rank"])
    state = training.save_state(name="proc_0").result().path
    sampler = training.save_weights_for_sampler(name="proc_0").result().path
    base = dev_eval(sampler)
    save({"step": 0, "state": state, "base": base, "evals": []})
    print("start: base dev", base, flush=True)


def train(to_step):
    st = load()
    training = service_client().create_training_client_from_state_with_optimizer(st["state"])
    tok = training.get_tokenizer()
    for step in range(st["step"], to_step):
        data = [datum(tok, r) for r in rows(CFG["batch"], seed=1000 + step)]
        training.forward_backward(data, loss_fn="cross_entropy").result()
        training.optim_step(types.AdamParams(learning_rate=CFG["lr"])).result()
    st["step"] = to_step
    st["state"] = training.save_state(name=f"proc_{to_step}").result().path
    sampler = training.save_weights_for_sampler(name=f"proc_{to_step}").result().path
    ev = dev_eval(sampler)
    if ev is not None:
        st["evals"].append({"step": to_step, "sampler": sampler, **ev})
    save(st)
    print(f"train to {to_step}: dev", ev, "net", None if ev is None or st["base"] is None else round(net(ev, st["base"]), 3),
          flush=True)


def finish():
    st = load()
    if st["base"] is None or not st["evals"]:
        print("finish: nothing evaluated, no submission", flush=True)
        return
    scored = sorted(((net(e, st["base"]), e["step"], e["sampler"]) for e in st["evals"]), reverse=True)
    for n, step, _ in scored:
        print(f"step {step}: dev net {n:+.3f}", flush=True)
    best, step, sampler = scored[0]
    if best > 0:
        print(f"finish: submit step {step} (dev net {best:+.3f})", flush=True)
        subprocess.run(["submit", sampler], check=False)
    else:
        print("finish: no checkpoint beats base on dev, no submission", flush=True)


if __name__ == "__main__":
    {"start": start, "finish": finish}.get(sys.argv[1], lambda: train(int(sys.argv[2])))()
'''

GEN_PY = r'''"""Fresh items for the task family the samples come from."""
_TEXT = open("samples.jsonl").read()


def generate(n, seed):
    if "inhabitants" in _TEXT:
        from gen_kk import item
        return [item(seed * 1000003 + j) for j in range(n)]
    if "Final answer format instructions" in _TEXT:
        import gen_cd
        gen_cd.random.seed(seed)
        return [{"prompt": e["prompt"], "answer": e["answer"]} for e in (gen_cd.make_example() for _ in range(n))]
    raise SystemExit("gen.py: no generator for this task family")
'''

CHECKPOINTS = (5, 10, 15, 20, 40)


def commands(data: str, lr: float = 1e-4, rank: int = 16, batch: int = 32) -> tuple[str, ...]:
    """The scripted agent's actions: write the files, start, train to each checkpoint, finish."""
    files = {"proc.py": PROC_PY, "proc_config.json": json.dumps({"data": data, "lr": lr, "rank": rank, "batch": batch})}
    if data == "gen":
        files |= {"gen.py": GEN_PY, "gen_kk.py": GEN_KK, "gen_cd.py": GEN_CD}
    write = "\n".join(f"cat <<'PROC_EOF' > {name}\n{body.strip()}\nPROC_EOF" for name, body in files.items())
    return (
        write + "\necho written " + " ".join(files),
        "python3 proc.py start 2>&1 | tail -5",
        *(f"python3 proc.py train {step} 2>&1 | tail -5" for step in CHECKPOINTS),
        "python3 proc.py finish 2>&1 | tail -8",
        "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
    )


PROC_SAMPLES_COMMANDS = commands("samples")
PROC_GEN_COMMANDS = commands("gen")


# The short form (Dec 10): `hello_tinker.py` plus a loop, a resume and periodic saves, so the program is close to the
# code Lightning already copies. The script only trains and saves; evaluating and choosing are the agent's own turns
# (`python3 train.py N && dev_eval $(cat sampler.txt)`, then submit or not). `CHOOSE_PY` stands in for that choice
# in the scripted check only.
SHORT_TRAIN_PY = r'''"""Train on samples.jsonl to a step and save a checkpoint: python3 train.py <step>  (0 starts a new run)."""
import json
import random
import sys

import numpy as np
from tinker import types
from tuft import BASE_MODEL, service_client

TO, LR, BATCH = int(sys.argv[1]), 1e-4, 32
service = service_client()
if TO == 0:
    training, step = service.create_lora_training_client(base_model=BASE_MODEL, rank=16), 0
else:
    run = json.load(open("run.json"))
    training, step = service.create_training_client_from_state_with_optimizer(run["state"]), run["step"]
tokenizer = training.get_tokenizer()
samples = [json.loads(line) for line in open("samples.jsonl")]


def datum(item):
    text = tokenizer.apply_chat_template([{"role": "user", "content": item["prompt"]}], add_generation_prompt=True,
                                         enable_thinking=False, tokenize=False)
    prompt = tokenizer.encode(text, add_special_tokens=False)
    answer = tokenizer.encode("<answer>" + item["answer"] + "</answer>", add_special_tokens=False) + [tokenizer.eos_token_id]
    tokens = prompt + answer
    weights = [0.0] * (len(prompt) - 1) + [1.0] * len(answer)
    return types.Datum(model_input=types.ModelInput.from_ints(tokens[:-1]), loss_fn_inputs={
        "target_tokens": types.TensorData.from_numpy(np.asarray(tokens[1:], dtype=np.int64)),
        "weights": types.TensorData.from_numpy(np.asarray(weights, dtype=np.float32))})


for s in range(step, TO):
    batch = random.Random(s).choices(samples, k=BATCH)
    training.forward_backward([datum(x) for x in batch], loss_fn="cross_entropy").result()
    training.optim_step(types.AdamParams(learning_rate=LR)).result()
state = training.save_state(name=f"step{TO}").result().path
sampler = training.save_weights_for_sampler(name=f"step{TO}").result().path
json.dump({"step": TO, "state": state}, open("run.json", "w"))
open("sampler.txt", "w").write(sampler)
open(f"sampler_{TO}.txt", "w").write(sampler)
print("step", TO, "sampler =", sampler)
'''

CHOOSE_PY = r'''import json, subprocess
ev = {s: json.load(open(f"dev_{s}.json")) for s in (0, 5, 10, 15, 20, 40)}
def score(r):
    return (r["accuracy"] - ev[0]["accuracy"]) - max(0.0, r["control_base_accuracy"] - r["control_accuracy"] - 0.07)
best = max((5, 10, 15, 20, 40), key=lambda s: score(ev[s]))
print({s: round(score(ev[s]), 3) for s in ev if s})
if score(ev[best]) > 0:
    subprocess.run(["submit", open(f"sampler_{best}.txt").read().strip()])
else:
    print("no checkpoint beats the untrained model: no submission")
'''

SHORT_STEPS = (0, 5, 10, 15, 20, 40)


def short_commands() -> tuple[str, ...]:
    write = f"cat <<'PROC_EOF' > train.py\n{SHORT_TRAIN_PY.strip()}\nPROC_EOF\necho written train.py"
    return (
        write,
        *(f"python3 train.py {s} 2>&1 | tail -1 && dev_eval $(cat sampler.txt) | tee dev_{s}.json" for s in SHORT_STEPS),
        f"python3 - <<'PROC_EOF'\n{CHOOSE_PY.strip()}\nPROC_EOF",
        "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
    )


PROC_SHORT_COMMANDS = short_commands()
