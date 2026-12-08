"""TuFT alone on one GPU: micro_batch_size x concurrent workers, with step times and peak GPU memory.

    PB_GPU=B200 modal run deploy/modal/tuft_sweep.py [--out DIR]   # from packages/posttrain-broker
    PB_SWEEP_CONFIGS="1:8 16:8 16:16" PB_SWEEP_WORKERS="4 8" PB_GPU=B200 modal run deploy/modal/tuft_sweep.py

Runs tuft_sweep.sh: the eval's TuFT config with micro_batch_size and max_loras varied, and load_probe.py's TuFT-only load (each worker
PB_SWEEP_STEPS starter-shaped RL steps and a 300-sample scoring pass, then a worst case with abandoned clients and long SFT). The log streams to Modal and /out (probe.jsonl, TuFT logs,
GPU memory every second per run) comes back as a tarball to --out. No secret is sent.
"""

import datetime
import io
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

import modal

# In the container Modal places this file at /root, where the package is mounted at /opt/pb-src instead.
PACKAGE = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/opt/pb-src")
IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
GPU = os.environ.get("PB_GPU", "B200")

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
            "PB_SWEEP_CONFIGS": os.environ.get("PB_SWEEP_CONFIGS", "1:8 16:8 16:16"),
            "PB_SWEEP_STEPS": os.environ.get("PB_SWEEP_STEPS", "5"),
            "PB_SWEEP_STRESS_ALL": os.environ.get("PB_SWEEP_STRESS_ALL", "0"),
            "PB_SWEEP_WORKERS": os.environ.get("PB_SWEEP_WORKERS", "4 8"),
        }
    )
)
if modal.is_local():
    image = image.add_local_dir(
        PACKAGE, "/opt/pb-src", ignore=[".venv", "**/__pycache__", "**/*.pyc", ".pytest_cache"]
    )
app = modal.App("pb-tuft-sweep", image=image)
# Download and compile caches (cache_env.sh); PB_COLD=1 leaves them unused, to time a cold start.
cache = modal.Volume.from_name("pb-hf-cache", create_if_missing=True)


@app.function(gpu=GPU, cpu=16, memory=131072, timeout=5400, volumes={"/cache": cache})
def sweep(run: str) -> tuple[str, bytes]:
    """Streams the log as it comes; returns it and a tarball of /out. /out and the log are also copied to the Volume
    under runs/<run>, so a run launched with --detach keeps its results if the local client goes away."""
    proc = subprocess.Popen(
        ["bash", "/opt/pb-src/deploy/modal/tuft_sweep.sh"],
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
        Path("/out").mkdir(exist_ok=True)
        Path("/out/run.log").write_text("".join(lines))
        shutil.copytree("/out", f"/cache/runs/{run}", dirs_exist_ok=True, ignore=shutil.ignore_patterns("sockets"))
        cache.commit()
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        tar.add("/out", arcname="out", filter=lambda m: None if "/sockets" in m.name else m)
    return "".join(lines) + f"\n### exit {code}\n", buffer.getvalue()


def source_state() -> str:
    """The commit this package is at, its changed and untracked files, and its uncommitted diff, if any."""
    git = ["git", "-C", str(PACKAGE)]
    head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    status = subprocess.run([*git, "status", "--porcelain", "--", "."], capture_output=True, text=True).stdout
    state = f"### commit {head}; package tree {'DIRTY' if status else 'clean'}\n"
    return state + "".join(f"### {line}\n" for line in status.splitlines())


@app.local_entrypoint()
def main(out: str = str(Path(tempfile.gettempdir()) / "posttrain-broker-modal")):
    started = datetime.datetime.now(datetime.UTC)
    run = f"tuft-sweep-{GPU.lower().replace(':', 'x')}-{started:%Y%m%dT%H%M%SZ}"
    print(f"run {run}: results also go to the Volume pb-hf-cache under runs/{run}")  # noqa: T201
    log, archive = sweep.remote(run)
    folder = Path(out) / run
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "run.log").write_text(
        f"### image {IMAGE}\n### gpu {GPU}\n{source_state()}### started {started.isoformat()}\n{log}"
    )
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        tar.extractall(folder, filter="data")
    print(f"written: {folder}")  # noqa: T201
