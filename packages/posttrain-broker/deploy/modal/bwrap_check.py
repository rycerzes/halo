"""The episode sandbox on a Modal GPU container: bwrap unprivileged under gVisor, the S2 gate, extra isolation probes.

    PB_GPU=B200 modal run deploy/modal/bwrap_check.py [--out DIR]   # from packages/posttrain-broker
    PB_GPU=B200 PB_RUN_TESTS=0 modal run deploy/modal/bwrap_check.py  # skip the package's unit tests

Runs on the public Halo vLLM image with nothing baked in but the Modal client. Everything else is installed when the
container starts, as a judges' rerun would have to: bubblewrap from apt, the broker's venv and the sandbox's own venv
under /opt, which is never bound into the sandbox. No secret is sent. The log records the commit and any uncommitted
diff of this package, and is written to --out (default: a folder under the system temp directory).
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
# Declared on the function itself, so the Modal UI and the container agree on the GPU.
GPU = os.environ.get("PB_GPU", "T4")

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
            "PB_RUN_TESTS": os.environ.get("PB_RUN_TESTS", "1"),
            "PB_COLD": os.environ.get("PB_COLD", "0"),
            "PB_MODAL": "1",
            "PB_IMAGE_TAG": IMAGE.rsplit(":", 1)[1],
        }
    )
)
if modal.is_local():
    image = image.add_local_dir(
        PACKAGE, "/opt/pb-src", ignore=[".venv", "**/__pycache__", "**/*.pyc", ".pytest_cache"]
    )
app = modal.App("pb-bwrap-check", image=image)
# Download caches shared by the Modal checks (cache_env.sh); PB_COLD=1 leaves them unused.
cache = modal.Volume.from_name("pb-hf-cache", create_if_missing=True)


@app.function(gpu=GPU, cpu=4, timeout=1800, volumes={"/cache": cache})
def check() -> str:
    """Streams each line to the Modal logs as it comes, and returns the whole log."""
    proc = subprocess.Popen(
        ["bash", "/opt/pb-src/deploy/modal/bwrap_check.sh"],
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


def source_state() -> str:
    """The commit this package is at, its changed and untracked files, and its uncommitted diff, if any."""
    git = ["git", "-C", str(PACKAGE)]
    head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    status = subprocess.run([*git, "status", "--porcelain", "--", "."], capture_output=True, text=True).stdout
    diff = subprocess.run([*git, "diff", "HEAD", "--", "."], capture_output=True, text=True).stdout
    state = f"### commit {head}; package tree {'DIRTY' if status else 'clean'}\n"
    state += "".join(f"### {line}\n" for line in status.splitlines())
    return state + (f"### uncommitted diff under test:\n{diff}" if diff else "")


@app.local_entrypoint()
def main(out: str = str(Path(tempfile.gettempdir()) / "posttrain-broker-modal")):
    started = datetime.datetime.now(datetime.UTC)
    log = f"### image {IMAGE}\n### gpu {GPU}\n{source_state()}### started {started.isoformat()}\n" + check.remote()
    path = Path(out) / f"bwrap-modal-{GPU.lower().replace(':', 'x')}-{started:%Y%m%dT%H%M%SZ}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(log)
    print(f"written: {path}")  # noqa: T201
