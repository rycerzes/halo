"""The eval's TuFT servers in Modal GPU Sandboxes, under the Modal credentials in the environment (the judges' keys).

`evaluate.py --tuft-on modal` starts a `RemoteTuftPool` before its preflight: N sandboxes, created in parallel from
`tuft_image()`, each serving TuFT behind one encrypted port, and leases them to episodes as it leases local servers.
The node only dials out: the broker reaches each server over HTTPS with TuFT's own key, which goes in as a runtime
Modal secret, never on a command line. Nothing here needs our Modal account: the image is built from the public Halo
vLLM image and pinned packages, with the student model baked in, and nothing is deployed or named but the app.

If fewer than N servers are healthy by the provisioning timeout, the eval goes on with those that are (and says so);
with none, it stops. Every sandbox is terminated when the pool closes (evaluate.py turns SIGTERM into a normal exit for
that), and each has its own Modal timeout of 3 hours, the eval's 2 plus start-up and margin, so none is left running
long on the judges' account if this process is killed outright. No idle timeout: TuFT gets no execs, so Modal would
count a working server as idle.
"""

import base64
import contextlib
import math
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import httpx

IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
PIN_DATE = "2026-12-04T00:00:00Z"
UV_VERSION = "0.13.13"
TUFT_VERSION = "0.2.2"
BASE_MODEL = "Qwen/Qwen3-0.6B"
HF_HOME = "/opt/pb/hf"
TUFT_PORT = 10610
APP_NAME = "pb-eval"
"""The Modal app the sandboxes belong to (session.py's default for the agent's sandboxes too, PB_MODAL_APP)."""
# The image's variables serve its own vLLM; none may reach TuFT's venv (as in eval_node.sh).
CLEAN = "env -u PYTHONPATH -u UV_OVERRIDE -u UV_INDEX_STRATEGY -u UV_BREAK_SYSTEM_PACKAGES -u UV_COMPILE_BYTECODE"

MICRO_BATCH = 8
MAX_LORAS = 16
SAMPLING_FRACTION = 0.2
"""The B200 sweep's pick (measurements/tuft-b200-sweep.md in the notes repo): an 8-worker RL update in 6.7 s, and the
long-SFT worst case at 144 of 179 GiB."""

CONFIG_TEMPLATE = """\
checkpoint_dir: "@CKPT@"
model_owner: posttrain-broker

supported_models:
  - model_name: "@MODEL@"
    model_path: "@MODEL@"
    max_model_len: 4096
    tensor_parallel_size: 1
    colocate: true
    sampling_memory_fraction: 0.4
    max_lora_rank: 32
    max_loras: 8

persistence:
  mode: DISABLE

telemetry:
  enabled: false

authorized_users:
  "@KEY@": posttrain-broker
"""
"""deploy/judge/tuft_config.yaml without its comments (a test keeps the two the same). It lives here because the
installed package has no deploy/ folder."""


def render_config(
    micro_batch: int | None = MICRO_BATCH,
    max_loras: int | None = MAX_LORAS,
    sampling_fraction: float | None = SAMPLING_FRACTION,
    checkpoint_dir: str = "/tmp/tuft/ckpt",
) -> str:
    """The server config with eval_node.sh's three edits; the key stays `@KEY@`, filled in inside the sandbox from
    its secret. None keeps the committed value (micro_batch None: TuFT's default of 1)."""
    lines = []
    for line in CONFIG_TEMPLATE.replace("@CKPT@", checkpoint_dir).replace("@MODEL@", BASE_MODEL).splitlines():
        if max_loras is not None and line.startswith("    max_loras:"):
            line = f"    max_loras: {max_loras}"
        if sampling_fraction is not None and line.startswith("    sampling_memory_fraction:"):
            line = f"    sampling_memory_fraction: {sampling_fraction}"
        lines.append(line)
        if micro_batch is not None and line.startswith("    max_loras:"):
            lines.append(f"    micro_batch_size: {micro_batch}")
    return "\n".join(lines) + "\n"


def launch_script(config: str) -> str:
    """The sandbox's command: write the config with the key from the environment, then run TuFT. The config travels
    base64-encoded and holds no key, so the command line shows none."""
    encoded = base64.b64encode(config.encode()).decode()
    fill = (
        "import base64, os; "
        "open('/tmp/tuft/config.yaml', 'w').write("
        f"base64.b64decode('{encoded}').decode().replace('@KEY@', os.environ['TUFT_API_KEY']))"
    )
    return (
        f'set -e; mkdir -p /tmp/tuft/ckpt; python3 -c "{fill}"; '
        f"exec {CLEAN} HF_HOME={HF_HOME} /opt/tuft/bin/python -m tuft launch --host 0.0.0.0 --port {TUFT_PORT} "
        "--config /tmp/tuft/config.yaml --checkpoint-dir /tmp/tuft/ckpt"
    )


def tuft_image() -> Any:
    """The public Halo vLLM image with TuFT in its own venv and the student model downloaded into the image."""
    import modal  # noqa: PLC0415  (only this path needs modal)

    return (
        modal.Image.from_registry(IMAGE)
        .entrypoint([])
        .run_commands(
            'command -v python >/dev/null || ln -s "$(command -v python3)" /usr/local/bin/python',
            f"python3 -m pip install -q --no-cache-dir 'uv=={UV_VERSION}'",
            f"{CLEAN} UV_EXCLUDE_NEWER={PIN_DATE} uv venv -q --python $(command -v python3) /opt/tuft",
            f"{CLEAN} UV_EXCLUDE_NEWER={PIN_DATE} uv pip install -q --python /opt/tuft/bin/python "
            f"'tuft=={TUFT_VERSION}'",
            f"{CLEAN} HF_HOME={HF_HOME} /opt/tuft/bin/python -c "
            f"\"from huggingface_hub import snapshot_download; snapshot_download('{BASE_MODEL}')\"",
        )
        .env({"HF_HOME": HF_HOME})
    )


@dataclass
class Server:
    """One TuFT sandbox: `handle` has `terminate()` and `poll()` (None while running), as a Modal Sandbox does."""

    index: int
    url: str
    handle: Any = field(repr=False)
    created_s: float = 0.0
    ready_s: float | None = None


def default_servers(concurrency: int, max_per_server: int) -> int:
    """Enough servers that no more than `max_per_server` episodes share one."""
    return max(1, math.ceil(concurrency / max_per_server))


class RemoteTuftPool:
    """N TuFT servers in Modal Sandboxes. `start()` returns the healthy ones' URLs; `close()` terminates them all.

    `create(index)` makes one server and returns (handle, url); `healthy(url)` says whether it answers. Both default to
    Modal and HTTP; tests pass fakes.
    """

    def __init__(
        self,
        count: int,
        api_key: str,
        *,
        gpu: str = "B200",
        timeout: float = 900,
        sandbox_timeout: int = 3 * 3600,
        micro_batch: int | None = MICRO_BATCH,
        max_loras: int | None = MAX_LORAS,
        sampling_fraction: float | None = SAMPLING_FRACTION,
        app_name: str = APP_NAME,
        create: Callable[[int], tuple[Any, str]] | None = None,
        healthy: Callable[[str], bool] | None = None,
        poll_interval: float = 5.0,
        log: Callable[[str], None] = print,
    ):
        if count < 1:
            raise ValueError("at least one TuFT server")
        self.count = count
        self.gpu = gpu
        self.timeout = timeout
        self.sandbox_timeout = sandbox_timeout
        self.config = render_config(micro_batch, max_loras, sampling_fraction)
        self.app_name = app_name
        self._api_key = api_key
        self._uses_modal = create is None
        self._create = create or self._modal_create
        self._healthy = healthy or _answers
        self.poll_interval = poll_interval
        self.log = log
        self.servers: list[Server] = []
        self.ready: list[Server] = []
        self.failed: list[str] = []
        self.started_at: float | None = None
        self.provision_s: float | None = None
        self._modal: tuple[Any, Any] | None = None

    def _modal_create(self, index: int) -> tuple[Any, str]:
        import modal  # noqa: PLC0415

        app, image = self._modal
        sandbox = modal.Sandbox.create(
            "bash",
            "-c",
            launch_script(self.config),
            app=app,
            image=image,
            gpu=self.gpu,
            cpu=8,
            memory=32768,
            timeout=self.sandbox_timeout,
            encrypted_ports=[TUFT_PORT],
            secrets=[modal.Secret.from_dict({"TUFT_API_KEY": self._api_key})],
        )
        try:
            return sandbox, sandbox.tunnels(timeout=max(1, int(self.timeout)))[TUFT_PORT].url
        except BaseException:
            sandbox.terminate()
            raise

    def start(self) -> list[str]:
        """Create every server, wait until each answers or the timeout passes, and return the healthy URLs. Servers
        not healthy by then are terminated; with none healthy, every server is terminated and RuntimeError says why."""
        self.started_at = time.monotonic()
        if self._uses_modal and self._modal is None:  # once, before the threads that create the servers
            import modal  # noqa: PLC0415

            self._modal = (modal.App.lookup(self.app_name, create_if_missing=True), tuft_image())
        self.log(f"TuFT on Modal: starting {self.count} x {self.gpu} (timeout {self.timeout:.0f} s)")

        def one(index: int) -> Server | None:
            try:
                handle, url = self._create(index)
            except Exception as error:  # noqa: BLE001  (a server that cannot be created is one fewer server)
                self.failed.append(f"server {index}: {type(error).__name__}: {str(error)[:300]}")
                return None
            return Server(index, url.rstrip("/"), handle, created_s=time.monotonic() - self.started_at)

        with ThreadPoolExecutor(max_workers=self.count) as executor:
            created = [s for s in executor.map(one, range(self.count)) if s is not None]
        self.servers = sorted(created, key=lambda s: s.index)
        waiting = list(self.servers)
        deadline = self.started_at + self.timeout
        while waiting:
            for server in list(waiting):
                if server.handle.poll() is not None:
                    self.failed.append(f"server {server.index}: exited before answering")
                    waiting.remove(server)
                elif self._healthy(server.url):
                    server.ready_s = time.monotonic() - self.started_at
                    self.ready.append(server)
                    waiting.remove(server)
            if not waiting or time.monotonic() >= deadline:
                break
            time.sleep(self.poll_interval)
        for server in waiting:
            self.failed.append(f"server {server.index}: not healthy after {self.timeout:.0f} s")
        self.provision_s = time.monotonic() - self.started_at
        self._terminate([s for s in self.servers if s not in self.ready])
        if not self.ready:
            self.close()
            raise RuntimeError(
                f"no TuFT server on Modal came up ({self.count} x {self.gpu} asked for): " + "; ".join(self.failed)
            )
        if len(self.ready) < self.count:
            self.log(f"TuFT on Modal: going on with {len(self.ready)} of {self.count}: " + "; ".join(self.failed))
        self.log(f"TuFT on Modal: {len(self.ready)} ready in {self.provision_s:.0f} s")
        return [s.url for s in sorted(self.ready, key=lambda s: s.index)]

    def record(self) -> dict:
        """What summary.json keeps about the pool."""
        return {
            "on": "modal",
            "gpu": self.gpu,
            "asked": self.count,
            "ready": len(self.ready),
            "provision_s": None if self.provision_s is None else round(self.provision_s, 1),
            "servers": [
                {"url": s.url, "created_s": round(s.created_s, 1), "ready_s": round(s.ready_s, 1)}
                for s in sorted(self.ready, key=lambda s: s.index)
                if s.ready_s is not None
            ],
            "failed": self.failed,
        }

    @staticmethod
    def _terminate(servers: list[Server]) -> None:
        for server in servers:  # every one: a failure to terminate one must not keep the rest running
            with contextlib.suppress(Exception):
                server.handle.terminate()

    def close(self) -> None:
        self._terminate(self.servers)

    def __enter__(self) -> "RemoteTuftPool":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _answers(url: str) -> bool:
    try:
        return httpx.get(f"{url}/api/v1/healthz", timeout=10).status_code == 200
    except httpx.HTTPError:
        return False


def modal_credentials(app_name: str = APP_NAME) -> str:
    """Preflight: the Modal credentials in the environment reach a workspace (looks up, or creates, the app)."""
    import modal  # noqa: PLC0415

    app = modal.App.lookup(app_name, create_if_missing=True)
    return f"Modal credentials work (app {app_name}, {app.app_id})"
