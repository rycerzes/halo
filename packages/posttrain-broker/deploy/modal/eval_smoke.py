"""Handoff task 2 on Modal: the eval command on a two-GPU node, base Lightning as the policy.

    PB_GPU=B200:2 modal run deploy/modal/eval_smoke.py [--out DIR]   # from packages/posttrain-broker

GPU 0 serves the policy with deploy/judge/serve_policy.sh; deploy/judge/eval_node.sh then runs as the judges would,
its one TuFT server on GPU 1, for two episodes each of st_kind and base_near, all four at once. PB_SMOKE_SETTINGS,
PB_SMOKE_EPISODES and PB_SMOKE_CONCURRENCY change that; PB_SMOKE_MBS, PB_SMOKE_MAX_LORAS and PB_SMOKE_FRACTION set
the TuFT config (the B200 sweep's pick: 8, 16 and 0.2). The log streams to Modal and the output folder (episodes,
summary.json, server logs, vLLM facts, decode probe, GPU memory every 5 s) comes back as a tarball to --out. Weights
and vLLM's compile cache sit on the Volume `pb-hf-cache`.

Handoff task 3 (BF16 vs NVFP4 Lightning) serves another checkpoint with PB_SMOKE_MODEL and PB_SMOKE_REVISION; first
PB_SMOKE_LOAD_ONLY=1 with PB_GPU=B200 checks that vLLM loads it, answers, and how fast it decodes, with no TuFT or
episode:

    PB_GPU=B200 PB_SMOKE_LOAD_ONLY=1 PB_SMOKE_MODEL=nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4 \
      PB_SMOKE_REVISION=bee7596271d1495f6992ae224aefde4410e816b8 modal run --detach deploy/modal/eval_smoke.py

No secret is sent: the models are public and TuFT gets a throwaway key. The exception is branched data collection:
PB_SMOKE_BRANCH holds `--branch-teacher` specs separated by `|`, and then NEBIUS_API_KEY and BASETEN_API_KEY, if set
locally, go to the container as a Modal secret made for this run (episodes take them out of their environment and
blank their values from every output):

    PB_GPU=B200:2 PB_SMOKE_MBS=8 PB_SMOKE_MAX_LORAS=16 PB_SMOKE_FRACTION=0.2 PB_SMOKE_SETTINGS=st_kind \
      PB_SMOKE_EPISODES=2 PB_SMOKE_CONCURRENCY=2 PB_SMOKE_DEADLINE=7200 \
      PB_SMOKE_BRANCH='kimi=moonshotai/Kimi-K3.1-Pro@nebius|ultra=...@baseten{...}' \
      NEBIUS_API_KEY=... BASETEN_API_KEY=... modal run --detach deploy/modal/eval_smoke.py

More TuFT servers: PB_GPU=B200:4 PB_SMOKE_TUFT_GPUS="1 2 3"; PB_SMOKE_MAX_PER_TUFT caps episodes per server (4),
PB_SMOKE_SEED is the judge seed (0), PB_SMOKE_CPU and PB_SMOKE_MEMORY_MB size the container (16, 131072).
"""

import datetime
import io
import os
import shutil
import signal
import subprocess
import tarfile
import tempfile
import threading
from pathlib import Path

import modal

# In the container Modal places this file at /root, where the package is mounted at /opt/pb-src instead.
PACKAGE = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/opt/pb-src")
IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
GPU = os.environ.get("PB_GPU", "B200:2")
# Spend cap: the script is stopped after PB_SMOKE_DEADLINE seconds (default 55 min: 6 of start-up, up to 40 of
# episodes, the probe) and its results are still saved; Modal's own timeout is 5 minutes later.
DEADLINE = int(os.environ.get("PB_SMOKE_DEADLINE", "3300"))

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
            "PB_SMOKE_SETTINGS": os.environ.get("PB_SMOKE_SETTINGS", "st_kind base_near"),
            "PB_SMOKE_EPISODES": os.environ.get("PB_SMOKE_EPISODES", "2"),
            "PB_SMOKE_CONCURRENCY": os.environ.get("PB_SMOKE_CONCURRENCY", "4"),
            "PB_SMOKE_MBS": os.environ.get("PB_SMOKE_MBS", ""),
            "PB_SMOKE_MAX_LORAS": os.environ.get("PB_SMOKE_MAX_LORAS", ""),
            "PB_SMOKE_FRACTION": os.environ.get("PB_SMOKE_FRACTION", ""),
            "PB_SMOKE_MODEL": os.environ.get("PB_SMOKE_MODEL", ""),
            "PB_SMOKE_REVISION": os.environ.get("PB_SMOKE_REVISION", ""),
            "PB_SMOKE_LOAD_ONLY": os.environ.get("PB_SMOKE_LOAD_ONLY", "0"),
            "PB_SMOKE_DEADLINE": str(DEADLINE),
            "PB_SMOKE_BRANCH": os.environ.get("PB_SMOKE_BRANCH", ""),
            "PB_SMOKE_BRANCH_EVERY": os.environ.get("PB_SMOKE_BRANCH_EVERY", ""),
            "PB_SMOKE_LAUNCH": os.environ.get("PB_SMOKE_LAUNCH", ""),
            "PB_SMOKE_TUFT_GPUS": os.environ.get("PB_SMOKE_TUFT_GPUS", "1"),
            "PB_SMOKE_MAX_PER_TUFT": os.environ.get("PB_SMOKE_MAX_PER_TUFT", "4"),
            "PB_SMOKE_SEED": os.environ.get("PB_SMOKE_SEED", "0"),
            "PB_SMOKE_ENTRY": os.environ.get("PB_SMOKE_ENTRY", "node"),
            "PB_SMOKE_TUFT_GPU": os.environ.get("PB_SMOKE_TUFT_GPU", "B200"),
            "PB_SMOKE_EXTRA": os.environ.get("PB_SMOKE_EXTRA", ""),
        }
    )
)
if modal.is_local():
    image = image.add_local_dir(
        PACKAGE, "/opt/pb-src", ignore=[".venv", "**/__pycache__", "**/*.pyc", ".pytest_cache"]
    )
app = modal.App("pb-eval-smoke", image=image)
TEACHER_KEYS = ("NEBIUS_API_KEY", "BASETEN_API_KEY")
# Always one secret, so the function has the same dependencies locally and in the container (Modal refuses to start
# it otherwise); it holds the teacher keys only when launched locally for branched collection.
teacher_keys = (
    {k: os.environ[k] for k in TEACHER_KEYS if os.environ.get(k)}
    if modal.is_local() and os.environ.get("PB_SMOKE_BRANCH")
    else {}
)
# PB_SMOKE_ENTRY=modal runs the judged layout (deploy/judge/eval_modal.sh: TuFT and the agent's sandboxes on Modal),
# which needs Modal keys inside the container, as the judges' node has them: taken from this environment at launch.
MODAL_KEYS = ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET")
if modal.is_local() and os.environ.get("PB_SMOKE_ENTRY") == "modal":
    missing = [k for k in MODAL_KEYS if not os.environ.get(k)]
    if missing:
        raise SystemExit(f"PB_SMOKE_ENTRY=modal needs {' and '.join(missing)} in the environment")
    teacher_keys |= {k: os.environ[k] for k in MODAL_KEYS}
secrets = [modal.Secret.from_dict(teacher_keys)]
# Download and compile caches (cache_env.sh); PB_COLD=1 leaves them unused, to time a cold start.
cache = modal.Volume.from_name("pb-hf-cache", create_if_missing=True)


CPU = float(os.environ.get("PB_SMOKE_CPU", "16"))
MEMORY_MB = int(os.environ.get("PB_SMOKE_MEMORY_MB", "131072"))


@app.function(gpu=GPU, cpu=CPU, memory=MEMORY_MB, timeout=DEADLINE + 300, volumes={"/cache": cache}, secrets=secrets)
def smoke(run: str) -> tuple[str, bytes]:
    """Streams the log as it comes; returns it and a tarball of /out (episode sockets left out)."""
    proc = subprocess.Popen(
        ["bash", "/opt/pb-src/deploy/modal/eval_smoke.sh"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,  # its own process group, so the deadline stops vLLM, TuFT and the episodes too
    )
    lines = []
    stopper = threading.Timer(DEADLINE, os.killpg, (proc.pid, signal.SIGKILL))
    stopper.start()
    try:
        for line in proc.stdout:
            print(line, end="", flush=True)  # noqa: T201
            lines.append(line)
        code = proc.wait()
        if code == -9:
            lines.append(f"### stopped at the {DEADLINE} s deadline\n")
    finally:
        stopper.cancel()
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
    model = os.environ.get("PB_SMOKE_MODEL", "") or "bf16"
    tag = model.rsplit("-", 1)[-1].lower() + ("-load" if os.environ.get("PB_SMOKE_LOAD_ONLY") == "1" else "")
    tag += "-branch" if os.environ.get("PB_SMOKE_BRANCH") else ""
    tag += "-launch" if os.environ.get("PB_SMOKE_LAUNCH") else ""
    run = f"eval-smoke-{GPU.lower().replace(':', 'x')}-{tag}-{started:%Y%m%dT%H%M%SZ}"
    print(f"run {run}: results also go to the Volume pb-hf-cache under runs/{run}")  # noqa: T201
    log, archive = smoke.remote(run)
    folder = Path(out) / run
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "run.log").write_text(
        f"### image {IMAGE}\n### gpu {GPU}\n{source_state()}### started {started.isoformat()}\n{log}"
    )
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        tar.extractall(folder, filter="data")
    print(f"written: {folder}")  # noqa: T201
