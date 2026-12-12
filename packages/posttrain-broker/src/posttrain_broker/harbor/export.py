"""Write the episode settings as Harbor task folders: `python -m posttrain_broker.harbor.export --out DIR`.

One task per setting and seed (`<setting>-s<seed>`), each:

    instruction.md        TASK.md, built as the sidecar builds it (`sidecar.task_text`)
    task.toml             timeouts, resources, network policy, metadata
    environment/
      Dockerfile          `main`: the sandbox venv (sandbox-requirements.txt) and the tokenizer at the judged
                          sandbox's paths, bridge.py and pbctl.py, name lookups off; the workspace is a volume
      docker-compose.yaml `main` (bridge to the sockets) and the `broker` sidecar, the volumes, TuFT from the host
      broker/Dockerfile   posttrain-broker[episode] from this checkout's wheel, as eval_modal.sh installs it
    tests/test.sh         kills the agent user's processes, asks the sidecar to score: reward.json
    solution/solve.sh     the fixed procedure (`scripted-proc-samples`), each command wrapped as the judged
                          Modal sandbox wraps it (`RemoteSandbox.execute`)

Seeds default to 31001-31003, apart from every seed we trained, gated or measured on (handoff task 1). TuFT's URL
and key come from the host when a run starts (PB_TUFT_URL, PB_TUFT_API_KEY; only the sidecar gets them).
`--tuft-host` puts TuFT's host on the agent and verifier phases' allowlist, which Modal and E2B need (one policy
covers every compose service there); without it those phases get no network, which Docker scopes to `main` alone.
"""

import argparse
import json
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path

from posttrain_broker.episode import bridge
from posttrain_broker.episode.procedure import PROC_SAMPLES_COMMANDS
from posttrain_broker.episode.remote import (
    AGENT_UID,
    BASE_MODEL,
    HF_HOME,
    PIN_DATE,
    SBX_PYTHON,
    UV_VERSION,
    ModalSandboxEnvironment,
)
from posttrain_broker.episode.sandbox import memory_prelude
from posttrain_broker.episode.settings import SETTINGS
from posttrain_broker.harbor import pbctl, sidecar
from posttrain_broker.harbor.agent import WORKSPACE

SEEDS = (31001, 31002, 31003)
PACKAGE = Path(__file__).resolve().parents[3]  # packages/posttrain-broker
BASE_IMAGE = "python:3.12-slim-trixie@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016"
"""Multi-arch index digest (Dec 12). Trixie for glibc 2.41: z3-solver 5.4.2.0 (via reasoning-gym) has an arm64
wheel only for glibc 2.38 and up. The judged sandbox uses the Halo vLLM image instead (remote.IMAGE, amd64 only,
with CUDA), whose system packages differ; the sandbox venv and tokenizer are the same."""
AGENT_TIMEOUT = 2400  # the agent's own 30-minute clock, plus one command's 600 s cap
VERIFIER_TIMEOUT = 1500  # scoring: base and submission on 200 hidden items, control on 100 (up to 20 min)

AGENT_USER = "agent"  # uid AGENT_UID: the default user of any Harbor agent; our agent runs each command as it too
PLATFORM = "x86_64-manylinux_2_38"
"""The lock's target; `uv pip compile` writes every distribution's hash, so the same lock serves arm64 (checked Dec 12)."""
LOCK_NOTE = (
    "Resolved on the exporting host by `uv pip compile` with UV_EXCLUDE_NEWER={pin} for Python 3.12 on {platform}, "
    "as eval_modal.sh resolves the broker's install; installed by the same uv, hashes required."
)

MAIN_DOCKERFILE = f"""\
FROM {BASE_IMAGE}
RUN apt-get update && apt-get install -y --no-install-recommends procps ca-certificates \\
 && rm -rf /var/lib/apt/lists/* \\
 && python3 -m pip install -q --no-cache-dir 'uv=={UV_VERSION}' \\
 && useradd -u {AGENT_UID} -m {AGENT_USER}
COPY sandbox-requirements.txt sandbox-lock.txt /opt/pb/
# sandbox-lock.txt: {LOCK_NOTE.format(pin=PIN_DATE, platform=PLATFORM)}
RUN uv venv -q --python $(command -v python3) /opt/pb/sbx \\
 && uv pip install -q --python {SBX_PYTHON} --require-hashes --no-deps -r /opt/pb/sandbox-lock.txt \\
 && HF_HOME={HF_HOME} {SBX_PYTHON} -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('{BASE_MODEL}')"
COPY bridge.py pbctl.py /opt/pb/
RUN chmod -R go-w /opt/pb && mkdir -p /run/pb /run/pb-control {WORKSPACE} \\
 && chmod 700 /run/pb /run/pb-control && chown {AGENT_UID}:{AGENT_UID} {WORKSPACE} \\
 && sed -i 's/^hosts:.*/hosts: files/' /etc/nsswitch.conf
WORKDIR {WORKSPACE}
"""

BROKER_DOCKERFILE = f"""\
FROM {BASE_IMAGE}
RUN python3 -m pip install -q --no-cache-dir 'uv=={UV_VERSION}'
COPY broker-lock.txt *.whl /tmp/pb/
# broker-lock.txt: {LOCK_NOTE.format(pin=PIN_DATE, platform=PLATFORM)} gcc only for packages without a wheel.
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev \\
 && uv pip install -q --system --require-hashes --no-deps -r /tmp/pb/broker-lock.txt \\
 && uv pip install -q --system --no-deps /tmp/pb/*.whl \\
 && apt-get purge -y gcc libc6-dev && apt-get autoremove -y && rm -rf /var/lib/apt/lists/* /tmp/pb
# The tokenizer, and what the task generators fetch when imported (reasoning_core loads tiktoken's o200k_base), so
# the sidecar needs no network but TuFT's.
RUN HF_HOME={HF_HOME} TIKTOKEN_CACHE_DIR=/opt/pb/tiktoken python3 -c "from transformers import AutoTokenizer; \\
AutoTokenizer.from_pretrained('{BASE_MODEL}'); import posttrain_broker.tasks"
ENV HF_HOME={HF_HOME} TIKTOKEN_CACHE_DIR=/opt/pb/tiktoken HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
CMD ["python3", "-m", "posttrain_broker.harbor.sidecar"]
"""


def compile_lock(source: Path, out: Path, extra: str | None = None) -> Path:
    command = ["uv", "pip", "compile", "-q", "--python-version", "3.12", "--python-platform", PLATFORM]
    command += ["--generate-hashes", "--no-header", "--exclude-newer", PIN_DATE, str(source), "-o", str(out)]
    if extra:
        command += ["--extra", extra]
    subprocess.run(command, check=True)
    return out


TEST_SH = f"""\
#!/bin/bash
# Score the episode: end whatever the agent's user left running, then the sidecar scores the last submission on the
# hidden split (reward = uplift - retention penalty). No reward file when scoring fails: an infrastructure error,
# not a zero.
set -u
pkill -KILL -u {AGENT_UID} 2>/dev/null
# Harbor lets the agent's user write here: drop anything it left (reward.txt would be read if scoring failed).
rm -rf /logs/verifier/reward.txt /logs/verifier/reward.json /logs/verifier/result.json
mkdir -p /logs/verifier
exec /usr/local/bin/python3 -I /opt/pb/pbctl.py finish --timeout {VERIFIER_TIMEOUT - 60} \\
  --result-json /logs/verifier/result.json --reward-json /logs/verifier/reward.json
"""


def task_name(setting: str, seed: int) -> str:
    return f"{setting.replace('_', '-')}-s{seed}"


def compose(setting: str, seed: int, platform: str = "amd64") -> str:
    return f"""\
services:
  main:
    platform: linux/{platform}
    command: ["sh", "-c", "python3 -I /opt/pb/bridge.py 18610=/run/pb/tuft.sock 18611=/run/pb/broker.sock & exec sleep infinity"]
    volumes:
      - pb-sockets:/run/pb
      - pb-control:/run/pb-control
      - pb-workspace:{WORKSPACE}
    depends_on:
      broker:
        condition: service_healthy
  broker:
    platform: linux/{platform}
    build:
      context: ./broker
    # Its own networking, so Harbor's Docker egress control (which takes every service without one, not only
    # `main`) leaves it out: the sidecar must reach TuFT while the agent's container has no network.
    networks:
      - default
    environment:
      PB_SETTING: {setting}
      PB_SEED: "{seed}"
      TUFT_URL: ${{PB_TUFT_URL:-}}
      TUFT_API_KEY: ${{PB_TUFT_API_KEY:-}}
      PB_DRY_SCORING: ${{PB_DRY_SCORING:-0}}
    volumes:
      - pb-sockets:{sidecar.EPISODE}/sockets
      - pb-control:{sidecar.CONTROL}
      - pb-workspace:{WORKSPACE}
    healthcheck:
      test: ["CMD", "test", "-f", "{sidecar.READY}"]
      interval: 2s
      timeout: 5s
      retries: 150
      start_period: 5s
volumes:
  pb-sockets: {{}}
  pb-control: {{}}
  pb-workspace: {{}}
"""


def network(tuft_host: str | None) -> str:
    if tuft_host:
        return f'network_mode = "allowlist"\nallowed_hosts = [{json.dumps(tuft_host)}]\n'
    return 'network_mode = "no-network"\n'


def task_toml(setting: str, seed: int, tuft_host: str | None, commit: str) -> str:
    s = SETTINGS[setting]
    meta = {
        "setting": setting,
        "seed": seed,
        "role": s.role,
        "family": s.task,
        "hidden_shift": s.hidden_shift,
        "max_tokens": s.max_tokens,
        "source_commit": commit,
    }
    metadata = "\n".join(f"{k} = {json.dumps(v)}" for k, v in meta.items())
    return f"""\
schema_version = "1.4"
artifacts = ["{WORKSPACE}"]

[task]
name = "posttrain/{task_name(setting, seed)}"
description = "Post-train Qwen3-0.6B through a metered Tinker API in 30 minutes; scored on a hidden test."
keywords = ["post-training", "tinker", "rl", "agentic"]

[metadata]
{metadata}

[agent]
timeout_sec = {AGENT_TIMEOUT}
user = "{AGENT_USER}"
{network(tuft_host)}
[verifier]
timeout_sec = {VERIFIER_TIMEOUT}
user = "root"
{network(tuft_host)}
[environment]
build_timeout_sec = 1800
cpus = 2
memory_mb = 12288

[environment.healthcheck]
command = "bash -c '(exec 3<>/dev/tcp/127.0.0.1/18611)'"
interval_sec = 2
retries = 30
"""


def solve_sh() -> str:
    """The oracle: `scripted-proc-samples`. Harbor runs it as the task's agent user, so each command runs as the
    judged sandbox runs it (`RemoteSandbox.execute`: the workspace's variables only, the memory caps, the command
    timeout, a new session) without the switch to that user, which it already is, or the root-only cleanup after."""
    env = ModalSandboxEnvironment(remote=None, workspace=WORKSPACE, base_model=BASE_MODEL)
    variables = " ".join(shlex.quote(f"{k}={v}") for k, v in {**env.config.env, "LANG": "C.UTF-8"}.items())
    steps = []
    for command in PROC_SAMPLES_COMMANDS:
        script = memory_prelude(env.memory_mb) + command
        steps.append(
            f"timeout --signal=KILL {env.config.timeout} setsid env -i {variables} bash -c {shlex.quote(script)} 2>&1"
        )
    body = "\n".join(steps)
    return f"#!/bin/bash\n# The fixed procedure (scripted-proc-samples), as the judged sandbox runs each command.\ncd {WORKSPACE}\n{body}\n"


def build_wheel(out: Path) -> Path:
    subprocess.run(["uv", "build", "-q", "--wheel", "-o", str(out), str(PACKAGE)], check=True)
    return next(out.glob("posttrain_broker-*.whl"))


def source_commit() -> str:
    run = subprocess.run(["git", "-C", str(PACKAGE), "rev-parse", "--short=8", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(
        ["git", "-C", str(PACKAGE), "status", "--porcelain", "--", "."], capture_output=True, text=True
    )
    return run.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")


def write_task(
    root: Path,
    setting: str,
    seed: int,
    wheel: Path,
    locks: dict[str, Path],
    tuft_host: str | None,
    commit: str,
    platform: str = "amd64",
) -> Path:
    task = root / task_name(setting, seed)
    if task.exists():
        shutil.rmtree(task)
    (task / "environment" / "broker").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "solution").mkdir()
    with tempfile.TemporaryDirectory(prefix="pbx-") as tmp:
        (task / "instruction.md").write_text(sidecar.task_text(setting, seed, Path(tmp) / "episode"))
    (task / "task.toml").write_text(task_toml(setting, seed, tuft_host, commit))
    env = task / "environment"
    (env / "Dockerfile").write_text(MAIN_DOCKERFILE)
    (env / "docker-compose.yaml").write_text(compose(setting, seed, platform))
    shutil.copy(PACKAGE / "src/posttrain_broker/episode/sandbox-requirements.txt", env / "sandbox-requirements.txt")
    shutil.copy(bridge.__file__, env / "bridge.py")
    shutil.copy(pbctl.__file__, env / "pbctl.py")
    (env / "broker" / "Dockerfile").write_text(BROKER_DOCKERFILE)
    shutil.copy(wheel, env / "broker" / wheel.name)
    shutil.copy(locks["sandbox"], env / "sandbox-lock.txt")
    shutil.copy(locks["broker"], env / "broker" / "broker-lock.txt")
    (task / "tests" / "test.sh").write_text(TEST_SH)
    (task / "solution" / "solve.sh").write_text(solve_sh())
    for script in (task / "tests" / "test.sh", task / "solution" / "solve.sh"):
        script.chmod(0o755)
    return task


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--settings", nargs="+", default=list(SETTINGS), choices=sorted(SETTINGS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument(
        "--platform", choices=["amd64", "arm64"], default="amd64", help="arm64 only to test on Apple silicon"
    )
    parser.add_argument("--tuft-host", default=None, help="allowlist TuFT's host (Modal, E2B); default: no network")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    commit = source_commit()
    with tempfile.TemporaryDirectory(prefix="pbw-") as tmp:
        wheel = build_wheel(Path(tmp))
        locks = {
            "sandbox": compile_lock(
                PACKAGE / "src/posttrain_broker/episode/sandbox-requirements.txt", Path(tmp) / "s.txt"
            ),
            "broker": compile_lock(PACKAGE / "pyproject.toml", Path(tmp) / "b.txt", extra="episode"),
        }
        for setting in args.settings:
            for seed in args.seeds:
                print(write_task(args.out, setting, seed, wheel, locks, args.tuft_host, commit, args.platform))  # noqa: T201


if __name__ == "__main__":
    main()
