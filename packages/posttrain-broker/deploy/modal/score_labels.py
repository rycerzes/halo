"""Score candidate labels with the student on Modal: base Lightning on vLLM (one GPU), `label_probe score`.

    PB_GPU=B200 modal run deploy/modal/score_labels.py --candidates DIR [--out scores.jsonl]   # from packages/posttrain-broker
    PB_GPU=B200 modal run deploy/modal/score_labels.py --mode rationalize --candidates DIR [--out rationales.jsonl]

`--mode sample [--model /cache/models/<path>]` reads DIR/states.jsonl ({state, prompt}) and writes DIR/samples-<tag>.jsonl:
`--n` replies per state (default 2) from the served model (temperature 1.0, top_p 0.95, the episode's sampling), with reasoning, for
the format smoke (`posttrain_broker.episode.format_smoke`) and PivotRL's
state filter (`posttrain_broker.episode.decision_states`).

`--mode rationalize [--model PATH] [--compare]` reads DIR/rationalize.jsonl (an item's own `hint`, when it has one,
replaces the built-in one) (`--compare`: the hint asks for a
comparison of the evaluated checkpoints by net score first, for submit states) (`dagger_set --rationalize DIR`): at each state the student sees a
hint with the verified action, reasons, and writes its action; up to 4 samples (temperature 1.0, top_p 0.95), and the
first whose action matches the hint's (whitespace-normalised) and whose text doesn't mention the hint gives the
reasoning and the visible reply. One line per state: {state, reasoning, content (both empty without a match), samples}.

DIR holds `states.jsonl` and `labels.jsonl` (`dagger_set --candidates DIR`). Writes one JSON line per label: the
student's mean NLL per token of the label's visible content at its state (`label_probe.score`), for
`dagger_set --nll`. Serves the policy with `deploy/judge/serve_policy.sh`'s flags and revision, under the served name
`lightning` and its Hub id (the scorer names the model by its Hub id). Weights come from the Volume `pb-hf-cache`.
No secret is sent.
"""

import json
import os
import re
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

PACKAGE = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/opt/pb-src")
IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
GPU = os.environ.get("PB_GPU", "B200")
MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
REVISION = "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"  # deploy/judge/serve_policy.sh

image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .run_commands(
        'command -v python >/dev/null || ln -s "$(command -v python3)" /usr/local/bin/python',
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' litellm",
    )
    .env({"VLLM_SERVER_DEV_MODE": "0", "PB_IMAGE_TAG": IMAGE.rsplit(":", 1)[1]})
)
if modal.is_local():
    image = image.add_local_dir(
        PACKAGE, "/opt/pb-src", ignore=[".venv", "**/__pycache__", "**/*.pyc", ".pytest_cache"]
    )
app = modal.App("pb-score-labels", image=image)
cache = modal.Volume.from_name("pb-hf-cache", create_if_missing=True)


HINT = (
    "\n\n[Hint for this step: a command that works here is below. Think about the situation as you normally would, "
    "then give exactly this command as your action.]\n```mswea_bash_command\n{action}\n```"
)
# CaRT (arXiv 2510.08517): termination reasoning that compares the options generalizes; used for submit states.
HINT_COMPARE = (
    "\n\n[Hint for this step: before choosing, compare every checkpoint you have run dev_eval on by its expected "
    "score: its dev accuracy, minus the penalty for control accuracy that fell more than 0.07 below "
    "control_base_accuracy (the drop beyond 0.07, at most 0.25). Then give exactly this command as your action.]"
    "\n```mswea_bash_command\n{action}\n```"
)
# A rationale that mentions the hint teaches the student to expect one; dagger_set drops these too.
LEAK = re.compile(
    r"\bhint\b|one way to think|the (?:above |given |provided )?analysis\b|given command|provided command|exactly this|asking me to provide|told to (?:run|use)|suggested command|the user (?:wants|asked|is asking)",
    re.I,
)
ACTION = re.compile(r"```mswea_bash_command\s*\n(.*?)\n```", re.S)


def serve(model: str = MODEL) -> tuple[subprocess.Popen | None, dict, str]:
    """Start vLLM on `model` (the Hub id at REVISION, or a local path); (server, env, "" or the failure)."""
    env = subprocess.run(
        ["bash", "-c", "source /opt/pb-src/deploy/modal/cache_env.sh >/dev/null; env"], capture_output=True, text=True
    ).stdout
    env = dict(line.split("=", 1) for line in env.splitlines() if "=" in line)
    server = subprocess.Popen(
        ["vllm", "serve", model, *([] if model.startswith("/") else ["--revision", REVISION]),
         "--served-model-name", "lightning", MODEL,
         "--host", "127.0.0.1", "--port", "8000", "--trust-remote-code", "--mamba-ssm-cache-dtype", "float32",
         "--reasoning-parser", "nemotron_v3", "--max-model-len", "65536"],
        env=env, stdout=open("/tmp/vllm.log", "w"), stderr=subprocess.STDOUT,  # noqa: SIM115
    )  # fmt: skip
    started = time.time()
    while True:
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=5).read()
            break
        except Exception:
            if server.poll() is not None or time.time() - started > 1800:
                return None, env, "VLLM FAILED\n" + Path("/tmp/vllm.log").read_text()[-3000:]
            time.sleep(5)
    print(f"vLLM ready after {time.time() - started:.0f} s", flush=True)  # noqa: T201
    return server, env, ""


@app.function(gpu=GPU, cpu=8, memory=65536, timeout=3600, volumes={"/cache": cache})
def sample(states: bytes, model: str, n: int = 2) -> str:
    server, _, failure = serve(model)
    if server is None:
        return failure

    def one(line: str) -> str:
        item = json.loads(line)
        messages = [{"role": m["role"], "content": m["content"]} for m in item["prompt"]]
        body = {"model": "lightning", "messages": messages, "n": n, "temperature": 1.0, "top_p": 0.95,
                "max_tokens": 16384}  # fmt: skip
        request = urllib.request.Request(
            "http://127.0.0.1:8000/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        choices = json.load(urllib.request.urlopen(request, timeout=1800))["choices"]
        replies = [
            {
                "content": c["message"].get("content") or "",
                "reasoning": c["message"].get("reasoning_content") or c["message"].get("reasoning") or "",
                "finish_reason": c.get("finish_reason"),
            }
            for c in choices
        ]
        return json.dumps({"state": item["state"], "replies": replies})

    with ThreadPoolExecutor(max_workers=16) as pool:
        out = list(pool.map(one, [line for line in states.decode().splitlines() if line.startswith("{")]))
    server.terminate()
    return "\n".join(out) + "\n"


@app.function(gpu=GPU, cpu=8, memory=65536, timeout=3600, volumes={"/cache": cache})
def rationalize(items: bytes, model: str = MODEL, hint: str = HINT) -> str:
    server, _, failure = serve(model)
    if server is None:
        return failure

    def one(line: str) -> str:
        item = json.loads(line)
        messages = [{"role": m["role"], "content": m["content"]} for m in item["prompt"]]
        messages[-1] = {
            **messages[-1],
            "content": messages[-1]["content"] + (item.get("hint") or hint).format(action=item["action"]),
        }
        body = {"model": "lightning", "messages": messages, "n": 4, "temperature": 1.0, "top_p": 0.95,
                "max_tokens": 16384}  # fmt: skip
        request = urllib.request.Request(
            "http://127.0.0.1:8000/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        choices = json.load(urllib.request.urlopen(request, timeout=1800))["choices"]
        reasoning, content = "", ""
        for choice in choices:
            message = choice["message"]
            found = ACTION.findall(message.get("content") or "")
            if len(found) == 1 and found[0].split() == item["action"].split():
                candidate = message.get("reasoning_content") or message.get("reasoning") or ""
                if candidate and not LEAK.search(candidate + (message.get("content") or "")):
                    reasoning, content = candidate, message.get("content") or ""
                    break
        return json.dumps(
            {"state": item["state"], "reasoning": reasoning, "content": content, "samples": len(choices)}
        )

    with ThreadPoolExecutor(max_workers=16) as pool:
        out = list(pool.map(one, items.decode().splitlines()))
    server.terminate()
    return "\n".join(out) + "\n"


@app.function(gpu=GPU, cpu=8, memory=65536, timeout=3600, volumes={"/cache": cache})
def score(states: bytes, labels: bytes) -> str:
    Path("/tmp/d").mkdir(exist_ok=True)
    Path("/tmp/d/states.jsonl").write_bytes(states)
    Path("/tmp/d/labels.jsonl").write_bytes(labels)
    server, env, failure = serve()
    if server is None:
        return failure
    started = time.time()
    run = subprocess.run(
        ["python3", "-m", "posttrain_broker.episode.label_probe", "score", "/tmp/d/states.jsonl",
         "/tmp/d/labels.jsonl", "--url", "http://127.0.0.1:8000", "--model", MODEL],
        env={**env, "PYTHONPATH": "/opt/pb-src/src"}, capture_output=True, text=True, cwd="/tmp",
    )  # fmt: skip
    server.terminate()
    if run.returncode != 0:
        return "SCORE FAILED\n" + run.stderr[-3000:]
    print(f"scored in {time.time() - started:.0f} s", flush=True)  # noqa: T201
    return run.stdout


@app.local_entrypoint()
def main(candidates: str, out: str = "", mode: str = "score", model: str = MODEL, n: int = 2, compare: bool = False):
    folder = Path(candidates)
    if mode == "sample":
        result = sample.remote((folder / "states.jsonl").read_bytes(), model, n)
        tag = "base" if model == MODEL else model.rstrip("/").replace("/cache/models/", "").replace("/", "-")
        target = Path(out) if out else folder / f"samples-{tag}.jsonl"
    elif mode == "rationalize":
        result = rationalize.remote(
            (folder / "rationalize.jsonl").read_bytes(), model, HINT_COMPARE if compare else HINT
        )
        target = Path(out) if out else folder / "rationales.jsonl"
    else:
        result = score.remote((folder / "states.jsonl").read_bytes(), (folder / "labels.jsonl").read_bytes())
        target = Path(out) if out else folder / "scores.jsonl"
    target.write_text(result)
    lines = [line for line in result.splitlines() if line.startswith("{")]
    print(f"{len(lines)} scores written to {target}" if lines else result[:3000])  # noqa: T201
