"""Before any episode: do the two servers an eval needs come up and hold load on one node?

    PB_GPU=B200:2 modal run deploy/modal/serve_check.py --trajectories DIR \
        [--pattern '*-kimi-*/trajectory.json'] [--out DIR]   # from packages/posttrain-broker

GPU 0 serves base Nemotron 3.5 Lightning on the image's vLLM 0.32 with Halo's flags; GPU 1 runs TuFT 0.2.2 with
Qwen3-0.6B. `load_probe.py` then replays agent conversation prefixes (the `trajectory.json` files under
--trajectories, e.g. teacher episodes) against vLLM, and starter-shaped RL steps plus scoring passes against TuFT,
alone and together. Weights are cached on the Modal Volume `pb-hf-cache`. No secret is sent: the model is public and
both servers get throwaway local keys. The log is written to --out (default: under the system temp directory).
"""

import datetime
import os
import subprocess
import tempfile
from pathlib import Path

import modal

# In the container Modal places this file at /root, where the package is mounted at /opt/pb-src instead.
PACKAGE = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/opt/pb-src")
IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
# Declared on the function itself, so the Modal UI and the container agree on the GPUs.
GPU = os.environ.get("PB_GPU", "B200:2")

image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .run_commands(
        # Modal finds the image's Python as `python`; this image only has `python3`.
        'command -v python >/dev/null || ln -s "$(command -v python3)" /usr/local/bin/python',
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'",
    )
    .env(
        {
            "VLLM_SERVER_DEV_MODE": "0",
            "PB_COLD": os.environ.get("PB_COLD", "0"),
            "PB_IMAGE_TAG": IMAGE.rsplit(":", 1)[1],
        }
    )
)
if modal.is_local():
    image = image.add_local_dir(
        PACKAGE, "/opt/pb-src", ignore=[".venv", "**/__pycache__", "**/*.pyc", ".pytest_cache"]
    )
app = modal.App("pb-serve-check", image=image)
# Download and compile caches (cache_env.sh); PB_COLD=1 leaves them unused, to time a cold start.
cache = modal.Volume.from_name("pb-hf-cache", create_if_missing=True)


@app.function(gpu=GPU, cpu=16, memory=131072, timeout=3600, volumes={"/cache": cache})
def check(trajectories: dict[str, str]) -> str:
    """Writes the trajectories where load_probe.py reads them, streams the log, and returns it."""
    folder = Path("/tmp/pb-trajectories")
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in trajectories.items():
        (folder / f"{name}.json").write_text(text)
    proc = subprocess.Popen(
        ["bash", "/opt/pb-src/deploy/modal/serve_check.sh"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    lines = []
    try:
        for line in proc.stdout:
            print(line, end="", flush=True)  # noqa: T201
            lines.append(line)
        code = proc.wait()
    finally:
        cache.commit()
    return "".join(lines) + f"\n### exit {code}\n"


@app.local_entrypoint()
def main(
    trajectories: str,
    pattern: str = "*/trajectory.json",
    out: str = str(Path(tempfile.gettempdir()) / "posttrain-broker-modal"),
):
    files = sorted(Path(trajectories).glob(pattern))
    if not files:
        raise SystemExit(f"no {pattern} under {trajectories}")
    started = datetime.datetime.now(datetime.UTC)
    payload = {f.parent.name: f.read_text() for f in files}
    log = f"### image {IMAGE}\n### gpu {GPU}\n### trajectories {len(payload)}\n### started {started.isoformat()}\n"
    log += check.remote(payload)
    path = Path(out) / f"serve-check-{GPU.lower().replace(':', 'x')}-{started:%Y%m%dT%H%M%SZ}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(log)
    print(f"written: {path}")  # noqa: T201
