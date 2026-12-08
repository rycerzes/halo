"""Where the agent's commands run: mini-swe-agent's bubblewrap environment with the network and PIDs unshared.

Each command gets a fresh sandbox with no network, a read-only system, the workspace mounted read-write, the
sandbox Python read-only, and the episode's sockets. A bridge started before each command makes TuFT and the
broker reachable on 127.0.0.1, and every process ends with the command. `LocalBridgeEnvironment` runs commands
unsandboxed with a host-side bridge, for development on machines without bwrap (macOS); it isolates nothing.
"""

import asyncio
import os
import shlex
import subprocess
import threading
from pathlib import Path
from typing import Any

from minisweagent.environments.extra.bubblewrap import BubblewrapEnvironment, BubblewrapEnvironmentConfig
from minisweagent.environments.local import LocalEnvironment, LocalEnvironmentConfig

from posttrain_broker.episode import bridge
from posttrain_broker.episode.workspace import BROKER_PORT, SANDBOX_API_KEY, TUFT_PORT

SOCKETS_IN_SANDBOX = "/run/pb"
BRIDGE_IN_SANDBOX = "/opt/pb/bridge.py"
_SYSTEM_DIRS = ("/usr", "/bin", "/lib", "/lib64", "/sbin", "/etc")
FULL_PROC = Path("/run/fullproc")
COMMAND_MEMORY_MB = 8192
"""Each sandboxed command's data limit. Without one, a runaway command (a Dec 8 episode's parser) filled the host's
memory and the OOM killer took the episode process with it, so the episode left no result."""


def memory_prelude(memory_mb: int | None) -> str:
    """Shell that caps the command's data and address space, so a large allocation fails with MemoryError instead of
    exhausting the host; empty for no cap. RLIMIT_DATA alone is not enough: gVisor (Modal) ignores it, where a 4 GB
    allocation passed a 2 GB `ulimit -d`; RLIMIT_AS holds there, and the sandbox's libraries (tinker, numpy,
    transformers' tokenizers, 32 threads) ran under 8 GB of it (Dec 8)."""
    if not memory_mb:
        return ""
    kb = memory_mb * 1024
    return f"ulimit -d {kb}\nulimit -v {kb}\n"


def sandbox_env(base_model: str, workspace: Path, python_bin: Path, hf_home: Path | None) -> dict[str, str]:
    env = {
        "PATH": f"{workspace}/bin:{python_bin}:/usr/local/bin:/usr/bin:/bin",
        "HOME": str(workspace),
        "TINKER_BASE_URL": f"http://127.0.0.1:{TUFT_PORT}",
        "TINKER_API_KEY": SANDBOX_API_KEY,
        "PB_BASE_MODEL": base_model,
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PAGER": "cat",
        "MANPAGER": "cat",
        "PIP_PROGRESS_BAR": "off",
        "TQDM_DISABLE": "1",
    }
    if hf_home is not None:
        env["HF_HOME"] = str(hf_home)
    return env


def python_prefixes(python: Path) -> list[str]:
    """Directories the sandbox must see for `python` to run: its venv, the interpreter it was made from, and every
    directory on the executable's symlink chain (uv links venvs through a minor-version directory such as
    `cpython-3.12-linux-x86_64-gnu` that points at the patch release; binding only the resolved path leaves that
    link dangling inside the sandbox)."""
    out = subprocess.run(
        [str(python), "-I", "-c", "import sys; print(sys.prefix); print(sys.base_prefix)"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    paths = {str(Path(p)) for p in out} | {str(Path(p).resolve()) for p in out} | {str(python.parent.parent)}
    link = python
    for _ in range(16):
        if not link.is_symlink():
            break
        target = Path(os.readlink(link))
        link = target if target.is_absolute() else link.parent / target
        paths.add(str(link.parent.parent))
    return sorted(paths)


def bwrap_args(workspace: Path, socket_dir: Path, python: Path, hf_home: Path | None) -> list[str]:
    # bwrap applies mounts in order: the fresh /tmp, /proc and /dev go first so that binds under them (a venv or
    # a workspace in /tmp) stay visible. --clearenv: bwrap passes on its caller's environment, which holds the
    # broker's keys; the sandbox gets only the variables set after it with --setenv.
    args = [
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--clearenv",
        "--tmpfs",
        "/tmp",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
    ]
    for directory in _SYSTEM_DIRS:
        args += ["--ro-bind-try", directory, directory]
    for prefix in python_prefixes(python):
        args += ["--ro-bind", prefix, prefix]
    if hf_home is not None:
        args += ["--ro-bind", str(hf_home), str(hf_home)]
    args += [
        "--bind",
        str(socket_dir),
        SOCKETS_IN_SANDBOX,
        "--ro-bind",
        bridge.__file__,
        BRIDGE_IN_SANDBOX,
    ]
    return args


def _probe_jail() -> subprocess.CompletedProcess:
    """One empty jail with the namespaces and the fresh /proc an episode's commands get."""
    return subprocess.run(
        [
            "env",
            "-i",
            "bwrap",
            "--unshare-all",
            "--die-with-parent",
            "--ro-bind",
            "/",
            "/",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "true",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )


def ensure_full_proc() -> str:
    """Make a bwrap jail able to mount its own /proc in this container, and say how; idempotent.

    The kernel mounts a fresh proc in a jail only while some proc mount in the container is fully visible. A GPU
    container's is not (the NVIDIA runtime mounts over /proc/driver/nvidia, and Docker masks more), so a clean procfs
    goes at FULL_PROC. Binding the host's /proc into the jail instead would expose the broker's environment. Raises
    when a jail still cannot start, with bwrap's message and the container flags it needs.
    """
    if _probe_jail().returncode == 0:
        return "a jail mounts /proc as is"
    FULL_PROC.mkdir(parents=True, exist_ok=True)
    mount = subprocess.run(["mount", "-t", "proc", "proc", str(FULL_PROC)], capture_output=True, text=True)
    probe = _probe_jail()
    if probe.returncode == 0:
        return f"mounted a clean proc at {FULL_PROC}"
    raise RuntimeError(
        f"bwrap cannot start a jail: {probe.stderr.strip() or probe.returncode}; mounting {FULL_PROC}: "
        f"{mount.stderr.strip() or 'done'}. Run the container as root with --cap-add SYS_ADMIN --security-opt "
        "seccomp=unconfined --security-opt apparmor=unconfined, or with --privileged."
    )


def bridge_prelude(python: str = "python3") -> str:
    """Shell that starts the bridge and waits until the broker port answers, printing nothing."""
    routes = f"{TUFT_PORT}={SOCKETS_IN_SANDBOX}/tuft.sock {BROKER_PORT}={SOCKETS_IN_SANDBOX}/broker.sock"
    return (
        f"{python} -I {BRIDGE_IN_SANDBOX} {routes} >/dev/null 2>&1 &\n"
        f"for _ in $(seq 200); do (exec 3<>/dev/tcp/127.0.0.1/{BROKER_PORT}) 2>/dev/null && break; sleep 0.02; done\n"
    )


class SandboxEnvironmentConfig(BubblewrapEnvironmentConfig):
    python: str = ""
    """The sandbox's Python (a venv with tinker, numpy and transformers)."""


class SandboxEnvironment(BubblewrapEnvironment):
    """bwrap sandbox for one episode; see the module docstring."""

    def __init__(
        self,
        *,
        workspace: Path,
        socket_dir: Path,
        python: Path,
        base_model: str,
        hf_home: Path | None = None,
        timeout: int = 600,
        memory_mb: int | None = COMMAND_MEMORY_MB,
        **kwargs: Any,
    ):
        self.memory_mb = memory_mb
        super().__init__(
            config_class=SandboxEnvironmentConfig,
            cwd=str(workspace),
            env=sandbox_env(base_model, workspace, python.parent, hf_home),
            timeout=timeout,
            # bwrap stays PID 1 inside the sandbox, so its own environment is readable there as /proc/1/environ:
            # start it with an empty one. --clearenv in bwrap_args covers the command bwrap runs.
            executable="env",
            wrapper_args=["-i", "bwrap", *bwrap_args(workspace, socket_dir, python, hf_home)],
            python=str(python),
            **kwargs,
        )

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        command = (
            memory_prelude(self.memory_mb)
            + bridge_prelude(shlex.quote(self.config.python))
            + action.get("command", "")
        )
        return super().execute({**action, "command": command}, cwd, timeout=timeout)

    def cleanup(self) -> None:
        """The workspace belongs to the episode, not to the environment: keep it."""
        if self.working_dir.exists() and not any(self.working_dir.iterdir()):
            self.working_dir.rmdir()


class HostBridge:
    """The bridge, run on the host in a thread (local development only)."""

    def __init__(self, socket_dir: Path):
        self.loop = asyncio.new_event_loop()
        routes = {TUFT_PORT: str(socket_dir / "tuft.sock"), BROKER_PORT: str(socket_dir / "broker.sock")}
        self.servers = self.loop.run_until_complete(bridge.serve(routes))
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        async def shutdown() -> None:
            for server in self.servers:
                server.close()
            tasks = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

        asyncio.run_coroutine_threadsafe(shutdown(), self.loop).result(timeout=10)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(timeout=5)
        self.loop.close()


class LocalBridgeEnvironment(LocalEnvironment):
    """Unsandboxed commands in the workspace with the same environment variables (development only)."""

    def __init__(
        self, *, workspace: Path, python: Path, base_model: str, hf_home: Path | None = None, timeout: int = 600
    ):
        env = sandbox_env(base_model, workspace, python.parent, hf_home)
        env.pop("HOME")
        env["PATH"] = env["PATH"] + ":" + os.environ.get("PATH", "")
        super().__init__(config_class=LocalEnvironmentConfig, cwd=str(workspace), env=env, timeout=timeout)

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        """Run the command in bash, as the bwrap sandbox does (mini-swe-agent's local environment uses /bin/sh,
        which is dash on Debian), with only the workspace's variables: the host's environment holds the operator's
        keys, and an agent that runs `env` would otherwise print them into its trajectory and its model's prompt."""
        variables = [f"{k}={v}" for k, v in self.config.env.items()] + ["LANG=C.UTF-8"]
        command = "exec env -i " + " ".join(shlex.quote(v) for v in variables)
        command += " bash -c " + shlex.quote(action.get("command", ""))
        return super().execute({**action, "command": command}, cwd, timeout=timeout)
