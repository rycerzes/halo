"""Score candidate labels with the student on Modal: base Lightning on vLLM (one GPU), `label_probe score`.

    PB_GPU=B200 modal run deploy/modal/score_labels.py --candidates DIR [--out scores.jsonl]   # from packages/posttrain-broker

DIR holds `states.jsonl` and `labels.jsonl` (`dagger_set --candidates DIR`). Writes one JSON line per label: the
student's mean NLL per token of the label's visible content at its state (`label_probe.score`), for
`dagger_set --nll`. Serves the policy with `deploy/judge/serve_policy.sh`'s flags and revision, under the served name
`lightning` and its Hub id (the scorer names the model by its Hub id). Weights come from the Volume `pb-hf-cache`.
No secret is sent.
"""

import os
import subprocess
import time
import urllib.request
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


@app.function(gpu=GPU, cpu=8, memory=65536, timeout=3600, volumes={"/cache": cache})
def score(states: bytes, labels: bytes) -> str:
    Path("/tmp/d").mkdir(exist_ok=True)
    Path("/tmp/d/states.jsonl").write_bytes(states)
    Path("/tmp/d/labels.jsonl").write_bytes(labels)
    env = subprocess.run(
        ["bash", "-c", "source /opt/pb-src/deploy/modal/cache_env.sh >/dev/null; env"], capture_output=True, text=True
    ).stdout
    env = dict(line.split("=", 1) for line in env.splitlines() if "=" in line)
    server = subprocess.Popen(
        ["vllm", "serve", MODEL, "--revision", REVISION, "--served-model-name", "lightning", MODEL,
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
                return "VLLM FAILED\n" + Path("/tmp/vllm.log").read_text()[-3000:]
            time.sleep(5)
    print(f"vLLM ready after {time.time() - started:.0f} s", flush=True)  # noqa: T201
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
def main(candidates: str, out: str = ""):
    folder = Path(candidates)
    result = score.remote((folder / "states.jsonl").read_bytes(), (folder / "labels.jsonl").read_bytes())
    target = Path(out) if out else folder / "scores.jsonl"
    target.write_text(result)
    lines = [line for line in result.splitlines() if line.startswith("{")]
    print(f"{len(lines)} scores written to {target}" if lines else result[:3000])  # noqa: T201
