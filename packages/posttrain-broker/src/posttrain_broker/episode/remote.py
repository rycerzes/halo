"""The agent's commands in a Modal Sandbox, for nodes where bwrap cannot start a jail (the judges' rerun).

One Sandbox per episode, its outbound network blocked. The broker stays on this machine: the sandbox's relay
(`relay.py`) listens on the same 127.0.0.1 ports the bwrap bridge did, and this machine dials into the sandbox's
one encrypted port and parks connections there, so nothing ever connects into this machine. Each command keeps the
bwrap jail's rules as far as a long-lived sandbox allows:

- it runs as an unprivileged user in a fresh session, with only the workspace's variables (`sandbox_env`) and the
  same memory caps; every process that user owns is killed when the command ends;
- /tmp and /dev/shm are emptied after every command, as each bwrap jail got a fresh /tmp (all but the workspace,
  when this machine's path for it is under /tmp);
- the system, the sandbox Python and the tokenizer cache belong to root and are read-only to that user; only the
  workspace is writable; the relay's token is readable by root only;
- name lookups through the C library fail (`/etc/nsswitch.conf` gets `hosts: files`). Outbound traffic is blocked,
  but Modal's own resolver (172.21.0.1, named in its read-only `/etc/resolv.conf`) still answers a query sent to it
  directly, so a DNS channel remains for a program that builds its own queries. The sandbox holds no secret: the
  hidden split and TuFT's key stay on this machine.

The workspace is built here as before, copied in at the start under the same absolute path, and copied back by
`cleanup()`, so the episode's outputs look as they did. Requires `modal` and Modal credentials in the environment.
"""

import asyncio
import io
import platform
import secrets
import shlex
import tarfile
import threading
import time
from pathlib import Path
from typing import Any

import modal
from minisweagent.environments.local import LocalEnvironment, LocalEnvironmentConfig
from minisweagent.utils.serialize import recursive_merge

from posttrain_broker.episode import relay
from posttrain_broker.episode.sandbox import COMMAND_MEMORY_MB, memory_prelude, sandbox_env
from posttrain_broker.episode.workspace import BROKER_PORT, TUFT_PORT

IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
PIN_DATE = "2026-12-04T00:00:00Z"
UV_VERSION = "0.13.13"
BASE_MODEL = "Qwen/Qwen3-0.6B"
RELAY_PORT = 17000
RELAY_READY = "/run/relay-ready"
"""Written by the sandbox's relay once it listens and the node has parked its first connection."""
AGENT_UID = 1000
SBX_PYTHON = "/opt/pb/sbx/bin/python"
"""Where eval_node.sh put the sandbox venv ($WORK/sbx with WORK=/opt/pb), so PATH reads the same to the agent."""
HF_HOME = "/opt/pb/hf"
CLEAN = "env -u PYTHONPATH -u UV_OVERRIDE -u UV_INDEX_STRATEGY -u UV_BREAK_SYSTEM_PACKAGES -u UV_COMPILE_BYTECODE"
_PACKAGE = Path(__file__).resolve().parent


def sandbox_image() -> modal.Image:
    """The public Halo vLLM image with the sandbox venv and the tokenizer, built from pinned versions."""
    return (
        modal.Image.from_registry(IMAGE)
        .entrypoint([])
        .run_commands(
            'command -v python >/dev/null || ln -s "$(command -v python3)" /usr/local/bin/python',
            f"python3 -m pip install -q --no-cache-dir 'uv=={UV_VERSION}'",
        )
        .add_local_file(_PACKAGE / "sandbox-requirements.txt", "/opt/pb/sandbox-requirements.txt", copy=True)
        .run_commands(
            f"{CLEAN} UV_EXCLUDE_NEWER={PIN_DATE} uv venv -q --python $(command -v python3) /opt/pb/sbx",
            f"{CLEAN} UV_EXCLUDE_NEWER={PIN_DATE} uv pip install -q --python {SBX_PYTHON} "
            "-r /opt/pb/sandbox-requirements.txt",
            f'HF_HOME={HF_HOME} {SBX_PYTHON} -c "from transformers import AutoTokenizer; '
            f"AutoTokenizer.from_pretrained('{BASE_MODEL}')\"",
            "chmod -R go-w /opt/pb",
        )
        .add_local_file(_PACKAGE / "relay.py", "/opt/pb/relay.py")
    )


def _run(sandbox: modal.Sandbox, script: str, *, stdin: bytes | None = None, timeout: int = 120) -> tuple[int, bytes]:
    process = sandbox.exec("bash", "-c", script, timeout=timeout, text=False)
    if stdin is not None:
        process.stdin.write(stdin)
        process.stdin.write_eof()
        process.stdin.drain()
    out = process.stdout.read()
    return process.wait(), out


class RemoteSandbox:
    """One episode's Modal Sandbox, its relay, and the dialer on this machine that serves it."""

    def __init__(
        self,
        app: modal.App,
        image: modal.Image,
        workspace: Path,
        socket_dir: Path,
        *,
        idle: int = 8,
        client: modal.Client | None = None,
    ):
        self.workspace = workspace
        self.sandbox = modal.Sandbox.create(
            "sleep",
            "infinity",
            app=app,
            image=image,
            cpu=2,
            memory=COMMAND_MEMORY_MB + 4096,
            timeout=6 * 3600,
            # block_network=True refuses open ports; an empty allowlist blocks all outbound traffic instead.
            outbound_cidr_allowlist=[],
            encrypted_ports=[RELAY_PORT],
            client=client,
        )
        token = secrets.token_urlsafe(24)
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as tar:
            tar.add(workspace, arcname=".")
        ws = shlex.quote(str(workspace))
        code, out = _run(
            self.sandbox,
            f"set -e; umask 077; head -c {len(token)} > /run/relay-token; umask 022; mkdir -p {ws}; "
            f"tar -xf - -C {ws}; chown -R {AGENT_UID}:{AGENT_UID} {ws}; "
            f"sed -i 's/^hosts:.*/hosts: files/' /etc/nsswitch.conf",
            stdin=token.encode() + buffer.getvalue(),
        )
        if code != 0:
            raise RuntimeError(f"sandbox setup failed ({code}): {out.decode(errors='replace')[-2000:]}")
        self.sandbox.exec(
            "python3",
            "-I",
            "/opt/pb/relay.py",
            "serve",
            str(RELAY_PORT),
            "/run/relay-token",
            f"--ready={RELAY_READY}",
            str(TUFT_PORT),
            str(BROKER_PORT),
        )
        tunnel = self.sandbox.tunnels(timeout=300)[RELAY_PORT]
        routes = {TUFT_PORT: str(socket_dir / "tuft.sock"), BROKER_PORT: str(socket_dir / "broker.sock")}
        self.dialer = relay.Dialer(tunnel.host, tunnel.port, token.encode(), routes, idle=idle)
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()
        self.task = asyncio.run_coroutine_threadsafe(self.dialer.run(), self.loop)
        self._wait_for_relay()

    def _wait_for_relay(self, timeout: float = 120) -> None:
        """Return once the sandbox's relay listens and holds a parked connection, so the first command reaches the
        broker. Without this a fast start lost the race: the first command's request found nothing on 127.0.0.1."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if _run(self.sandbox, f"test -e {RELAY_READY}", timeout=30)[0] == 0:
                return
            time.sleep(0.5)
        self.close()
        raise RuntimeError(
            f"the sandbox relay was not ready after {timeout:.0f} s (dial failures: {self.dialer.failures})"
        )

    def run_as_root(self, script: str, *, stdin: bytes | None = None, timeout: int = 120) -> tuple[int, str]:
        """Run `script` as root in the sandbox, outside any command's rules: for checks that look at the sandbox from
        outside the agent (`check_sandbox.py`)."""
        code, out = _run(self.sandbox, script, stdin=stdin, timeout=timeout)
        return code, out.decode("utf-8", errors="replace")

    def processes_running(self, text: str) -> list[str]:
        """Command lines of the sandbox's processes that contain `text` (the text is sent on stdin, so the scan's own
        command line never matches)."""
        scan = (
            "import os, sys\n"
            "text = sys.stdin.read()\n"
            "for pid in filter(str.isdigit, os.listdir('/proc')):\n"
            "    try:\n"
            "        line = open(f'/proc/{pid}/cmdline', 'rb').read().replace(b'\\0', b' ').decode(errors='replace')\n"
            "    except OSError:\n"
            "        continue\n"
            "    if text in line and int(pid) != os.getpid():\n"
            "        print(line.strip())\n"
        )
        _, out = self.run_as_root(f"python3 -I -c {shlex.quote(scan)}", stdin=text.encode())
        return [line for line in out.splitlines() if line.strip()]

    def execute(self, command: str, env: dict[str, str], timeout: int) -> tuple[int, str, bool]:
        """Run one command as the agent user; returns (exit code, output, timed out)."""
        variables = " ".join(shlex.quote(f"{k}={v}") for k, v in {**env, "LANG": "C.UTF-8"}.items())
        ws = shlex.quote(str(self.workspace))
        script = (
            f"cd {shlex.quote(str(self.workspace))} && "
            f"timeout --signal=KILL {int(timeout)} setpriv --reuid={AGENT_UID} --regid={AGENT_UID} --clear-groups "
            f"setsid env -i {variables} bash -c {shlex.quote(command)} 2>&1; code=$?; "
            f"pkill -KILL -u {AGENT_UID} 2>/dev/null; "
            # The workspace keeps this machine's path, which can be under /tmp (an --out of /tmp/eval-seed0): spare
            # it and what is in it. Its parent directories stay because they are not empty.
            f"find /tmp /dev/shm -mindepth 1 -not -path {ws} -not -path {ws}/'*' -delete 2>/dev/null; "
            "exit $code"
        )
        started = time.monotonic()
        code, out = _run(self.sandbox, script, timeout=int(timeout) + 60)
        # `timeout --signal=KILL` exits 137, as does a command killed for memory: only the clock tells them apart.
        timed_out = code == 137 and time.monotonic() - started >= timeout
        return code, out.decode("utf-8", errors="replace"), timed_out

    def close(self) -> None:
        """Copy the workspace back over the local one, stop the dialer, terminate the sandbox."""
        try:
            ws = shlex.quote(str(self.workspace))
            code, out = _run(self.sandbox, f"tar -cf - -C {ws} .", timeout=600)
            if code == 0:
                with tarfile.open(fileobj=io.BytesIO(out), mode="r:") as tar:
                    tar.extractall(self.workspace, filter="data")
        finally:
            self.sandbox.terminate()
            asyncio.run_coroutine_threadsafe(self._stop_dialer(), self.loop).result(timeout=30)
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join(timeout=10)

    async def _stop_dialer(self) -> None:
        """Cancel the dialer and every connection it holds, and wait for them, so none is left pending."""
        self.task.cancel()
        others = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        for task in others:
            task.cancel()
        await asyncio.gather(*others, return_exceptions=True)


class ModalEnvironmentConfig(LocalEnvironmentConfig):
    python: str = SBX_PYTHON


class ModalSandboxEnvironment(LocalEnvironment):
    """mini-swe-agent environment over `RemoteSandbox`, returning what the bwrap environment returned."""

    def __init__(
        self,
        *,
        remote: RemoteSandbox,
        workspace: Path,
        base_model: str,
        timeout: int = 600,
        memory_mb: int | None = COMMAND_MEMORY_MB,
    ):
        super().__init__(
            config_class=ModalEnvironmentConfig,
            cwd=str(workspace),
            env=sandbox_env(base_model, workspace, Path(SBX_PYTHON).parent, Path(HF_HOME)),
            timeout=timeout,
        )
        self.remote = remote
        self.memory_mb = memory_mb

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        command = action.get("command", "")
        timeout = timeout or self.config.timeout
        try:
            code, out, timed_out = self.remote.execute(
                memory_prelude(self.memory_mb) + command, self.config.env, timeout
            )
            if timed_out:
                output = {
                    "output": out,
                    "returncode": -1,
                    "exception_info": f"An error occurred while executing the command: Command "
                    f"'{command}' timed out after {timeout} seconds",
                    "extra": {"exception_type": "TimeoutExpired"},
                }
            else:
                output = {"output": out, "returncode": code, "exception_info": ""}
        except Exception as error:  # noqa: BLE001  (as the bwrap environment: the agent sees the error)
            output = {
                "output": "",
                "returncode": -1,
                "exception_info": f"An error occurred while executing the command: {error}",
                "extra": {"exception_type": type(error).__name__, "exception": str(error)},
            }
        self._check_finished(output)
        return output

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        """As the bwrap environment: never this machine's environment variables."""
        return recursive_merge(self.config.model_dump(), platform.uname()._asdict(), kwargs)

    def cleanup(self) -> None:
        self.remote.close()
