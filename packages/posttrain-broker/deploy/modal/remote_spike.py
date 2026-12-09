"""Spike for the remote eval layout: TuFT in a Modal GPU Sandbox, the agent's sandbox a Modal CPU Sandbox with its
outbound network blocked, and this machine (the judges' node) reaching both only by dialing out.

    python deploy/modal/remote_spike.py [--gpu L4] [--park-minutes 6] [--out DIR]   # from packages/posttrain-broker

Run it with a Python that has `modal` and this package (`pip install -e '.[episode]' modal`). It checks, in order:
1. TuFT comes up behind an encrypted tunnel (time from create to a healthy /api/v1/healthz, from here).
2. The agent sandbox starts with outbound traffic blocked plus one encrypted port, and its relay accepts our dialer.
3. From inside the sandbox: 127.0.0.1 requests reach a server on this machine through the relay (latency over 20),
   and direct internet (an HTTPS fetch, a raw TCP connect) fails.
4. From here, a tinker client drives TuFT through its tunnel: capabilities, a LoRA client on Qwen3-0.6B, one
   forward_backward + optim_step, save for sampling, one sample (time of each).
5. After --park-minutes of idle, a request through the relay still goes through (parked connections survive).
Everything it starts is terminated at the end; the log and timings go to --out.
"""

import argparse
import asyncio
import contextlib
import datetime
import json
import secrets
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import modal

PACKAGE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE / "src"))
from posttrain_broker.episode import relay  # noqa: E402
from posttrain_broker.episode.workspace import BROKER_PORT, TUFT_PORT  # noqa: E402

IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
PIN_DATE = "2026-12-04T00:00:00Z"
UV_VERSION = "0.13.13"
TUFT_VERSION = "0.2.2"
BASE_MODEL = "Qwen/Qwen3-0.6B"
RELAY_PORT = 17000
TUFT_LISTEN = 10610
# The image's variables serve its own vLLM; none may reach TuFT's or the sandbox's venvs (as in eval_node.sh).
CLEAN = "env -u PYTHONPATH -u UV_OVERRIDE -u UV_INDEX_STRATEGY -u UV_BREAK_SYSTEM_PACKAGES -u UV_COMPILE_BYTECODE"

base = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .run_commands(
        'command -v python >/dev/null || ln -s "$(command -v python3)" /usr/local/bin/python',
        f"python3 -m pip install -q --no-cache-dir 'uv=={UV_VERSION}'",
    )
)
tuft_image = base.run_commands(
    f"{CLEAN} UV_EXCLUDE_NEWER={PIN_DATE} uv venv -q --python $(command -v python3) /opt/tuft",
    f"{CLEAN} UV_EXCLUDE_NEWER={PIN_DATE} uv pip install -q --python /opt/tuft/bin/python 'tuft=={TUFT_VERSION}'",
).add_local_file(PACKAGE / "deploy/judge/tuft_config.yaml", "/opt/pb/tuft_config.yaml")
sandbox_image = (
    base.add_local_file(
        PACKAGE / "src/posttrain_broker/episode/sandbox-requirements.txt",
        "/opt/pb/sandbox-requirements.txt",
        copy=True,
    )
    .run_commands(
        f"{CLEAN} UV_EXCLUDE_NEWER={PIN_DATE} uv venv -q --python $(command -v python3) /opt/sbx",
        f"{CLEAN} UV_EXCLUDE_NEWER={PIN_DATE} uv pip install -q --python /opt/sbx/bin/python "
        "-r /opt/pb/sandbox-requirements.txt",
        f'HF_HOME=/opt/hf /opt/sbx/bin/python -c "from transformers import AutoTokenizer; '
        f"AutoTokenizer.from_pretrained('{BASE_MODEL}')\"",
    )
    .add_local_file(PACKAGE / "src/posttrain_broker/episode/relay.py", "/opt/pb/relay.py")
)

LOG: list[str] = []


def log(msg: str) -> None:
    line = f"[{datetime.datetime.now(datetime.UTC):%H:%M:%S}] {msg}"
    print(line, flush=True)  # noqa: T201
    LOG.append(line)


def start_tuft(app: modal.App, gpu: str, key: str, cache: modal.Volume) -> tuple[modal.Sandbox, str, float]:
    started = time.monotonic()
    script = (
        "set -e; mkdir -p /tmp/tuft/ckpt; "
        f"sed -e 's#@CKPT@#/tmp/tuft/ckpt#' -e 's#@KEY@#{key}#' -e 's#@MODEL@#{BASE_MODEL}#g' "
        "/opt/pb/tuft_config.yaml > /tmp/tuft/config.yaml; "
        f"HF_HOME=/cache/hf {CLEAN} /opt/tuft/bin/python -m tuft launch --host 0.0.0.0 --port {TUFT_LISTEN} "
        "--config /tmp/tuft/config.yaml --checkpoint-dir /tmp/tuft/ckpt"
    )
    sb = modal.Sandbox.create(
        "bash",
        "-c",
        script,
        app=app,
        image=tuft_image,
        gpu=gpu,
        cpu=8,
        memory=32768,
        timeout=3600,
        encrypted_ports=[TUFT_LISTEN],
        volumes={"/cache": cache},
    )
    url = sb.tunnels(timeout=300)[TUFT_LISTEN].url
    log(f"tuft sandbox {sb.object_id} created in {time.monotonic() - started:.1f}s; tunnel {url}")
    while time.monotonic() - started < 1200:
        try:
            if urllib.request.urlopen(f"{url}/api/v1/healthz", timeout=10).status == 200:
                break
        except Exception:  # noqa: BLE001
            pass
        if sb.poll() is not None:
            raise RuntimeError(f"tuft exited {sb.returncode}: {sb.stderr.read()[-3000:]}")
        time.sleep(5)
    ready = time.monotonic() - started
    log(f"tuft healthy {ready:.1f}s after create")
    return sb, url, ready


def start_agent_sandbox(app: modal.App, token: str) -> tuple[modal.Sandbox, str, int, str]:
    started = time.monotonic()
    variants = [
        ("block_network=True", {"block_network": True}),
        ("outbound_cidr_allowlist=[]", {"outbound_cidr_allowlist": []}),
    ]
    sb = mode = None
    for name, kwargs in variants:
        try:
            sb = modal.Sandbox.create(
                "sleep",
                "infinity",
                app=app,
                image=sandbox_image,
                cpu=2,
                memory=8192,
                timeout=3600,
                encrypted_ports=[RELAY_PORT],
                **kwargs,
            )
            mode = name
            break
        except Exception as error:  # noqa: BLE001
            log(f"agent sandbox with {name} refused: {error!r}")
    if sb is None:
        raise RuntimeError("no network-blocked variant could be created")
    proc = sb.exec("bash", "-c", "umask 077; cat > /run/relay-token")
    proc.stdin.write(token.encode())
    proc.stdin.write_eof()
    proc.stdin.drain()
    proc.wait()
    sb.exec(
        "python3",
        "-I",
        "/opt/pb/relay.py",
        "serve",
        str(RELAY_PORT),
        "/run/relay-token",
        str(TUFT_PORT),
        str(BROKER_PORT),
    )
    tunnel = sb.tunnels(timeout=300)[RELAY_PORT]
    log(
        f"agent sandbox {sb.object_id} ({mode}) up in {time.monotonic() - started:.1f}s; relay tunnel "
        f"{tunnel.host}:{tunnel.port}"
    )
    return sb, tunnel.host, tunnel.port, mode


def in_sandbox(sb: modal.Sandbox, code: str, timeout: int = 300) -> str:
    proc = sb.exec("/opt/sbx/bin/python", "-c", code, timeout=timeout)
    out = proc.stdout.read()
    err = proc.stderr.read()
    proc.wait()
    return (out + (f"\n[stderr] {err[-2000:]}" if err.strip() else "")).strip()


PROBE = f"""
import json, socket, time, urllib.request
times = []
for _ in range(20):
    t = time.perf_counter()
    body = urllib.request.urlopen("http://127.0.0.1:{TUFT_PORT}/probe", timeout=60).read()
    times.append(time.perf_counter() - t)
assert body == b"hello from node", body
out = {{"relay_ms": sorted(x * 1000 for x in times)}}
for name, fn in [
    ("https_fetch", lambda: urllib.request.urlopen("https://pypi.org/simple/", timeout=8).status),
    ("tcp_1.1.1.1_443", lambda: socket.create_connection(("1.1.1.1", 443), timeout=8).close()),
    ("dns", lambda: socket.getaddrinfo("pypi.org", 443)),
]:
    try:
        fn()
        out[name] = "REACHED"
    except Exception as error:
        out[name] = "blocked: " + type(error).__name__ + ": " + str(error)[:120]
print(json.dumps(out))
"""


async def node_target(path: str):
    async def handle(reader, writer):
        while (await reader.readline()) not in (b"\r\n", b""):
            pass
        body = b"hello from node"
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s" % (len(body), body))
        await writer.drain()
        writer.close()

    return await asyncio.start_unix_server(handle, path)


def run_loop_in_thread() -> asyncio.AbstractEventLoop:
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    return loop


def tinker_check(url: str, key: str) -> dict:
    # The node's packages, not the images': imported here so the image definitions above load without them.
    import numpy as np  # noqa: PLC0415
    import tinker  # noqa: PLC0415
    from tinker import types  # noqa: PLC0415

    timings = {}
    t = time.monotonic()
    service = tinker.ServiceClient(base_url=url, api_key=key)
    caps = service.get_server_capabilities()
    timings["capabilities_s"] = time.monotonic() - t
    t = time.monotonic()
    training = service.create_lora_training_client(base_model=BASE_MODEL, rank=8)
    timings["create_lora_s"] = time.monotonic() - t
    tokenizer = training.get_tokenizer()
    tokens = tokenizer.encode("The capital of France is Paris.", add_special_tokens=True)
    datum = types.Datum(
        model_input=types.ModelInput.from_ints(tokens[:-1]),
        loss_fn_inputs={
            "target_tokens": types.TensorData.from_numpy(np.asarray(tokens[1:], dtype=np.int64)),
            "weights": types.TensorData.from_numpy(np.ones(len(tokens) - 1, dtype=np.float32)),
        },
    )
    t = time.monotonic()
    training.forward_backward([datum], loss_fn="cross_entropy").result()
    training.optim_step(types.AdamParams(learning_rate=1e-4)).result()
    timings["first_step_s"] = time.monotonic() - t
    t = time.monotonic()
    for _ in range(3):
        training.forward_backward([datum], loss_fn="cross_entropy").result()
        training.optim_step(types.AdamParams(learning_rate=1e-4)).result()
    timings["next_3_steps_s"] = time.monotonic() - t
    t = time.monotonic()
    sampler_path = training.save_weights_for_sampler(name="spike").result().path
    sampler = service.create_sampling_client(model_path=sampler_path)
    timings["save_for_sampling_s"] = time.monotonic() - t
    t = time.monotonic()
    result = sampler.sample(
        prompt=types.ModelInput.from_ints(tokenizer.encode("The capital of France is", add_special_tokens=True)),
        num_samples=1,
        sampling_params=types.SamplingParams(max_tokens=16, temperature=0.0),
    ).result()
    timings["sample_s"] = time.monotonic() - t
    timings["sample_text"] = tokenizer.decode(result.sequences[0].tokens)
    timings["models"] = [m.model_name for m in getattr(caps, "supported_models", [])]
    return timings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", default="L4")
    parser.add_argument("--park-minutes", type=float, default=6)
    parser.add_argument("--out", default=str(Path(tempfile.gettempdir()) / "pb-remote-spike"))
    args = parser.parse_args()
    started = datetime.datetime.now(datetime.UTC)
    out = Path(args.out) / f"remote-spike-{args.gpu.lower()}-{started:%Y%m%dT%H%M%SZ}"
    out.mkdir(parents=True, exist_ok=True)
    head = subprocess.run(["git", "-C", str(PACKAGE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    dirty = subprocess.run(
        ["git", "-C", str(PACKAGE), "status", "--porcelain", "--", "."], capture_output=True, text=True
    ).stdout
    log(f"commit {head.strip()} tree {'DIRTY' if dirty else 'clean'}; image {IMAGE}; gpu {args.gpu}")
    results: dict = {"gpu": args.gpu}
    app = modal.App.lookup("pb-remote-spike", create_if_missing=True)
    cache = modal.Volume.from_name("pb-hf-cache", create_if_missing=True)
    key = "tml-" + secrets.token_urlsafe(24)
    token = secrets.token_urlsafe(24)
    sandboxes: list[modal.Sandbox] = []
    loop = run_loop_in_thread()
    try:
        log("building images and starting TuFT and the agent sandbox")
        tuft_box: dict = {}

        def tuft_thread():
            try:
                tuft_box["value"] = start_tuft(app, args.gpu, key, cache)
            except Exception as error:  # noqa: BLE001
                tuft_box["error"] = error

        thread = threading.Thread(target=tuft_thread)
        thread.start()
        agent, host, port, mode = start_agent_sandbox(app, token)
        sandboxes.append(agent)
        results["network_mode"] = mode

        sock = str(Path(tempfile.mkdtemp()) / "node.sock")
        asyncio.run_coroutine_threadsafe(node_target(sock), loop).result()
        dialer = relay.Dialer(host, port, token.encode(), {TUFT_PORT: sock, BROKER_PORT: sock}, idle=4)
        dial_task = asyncio.run_coroutine_threadsafe(dialer.run(), loop)
        time.sleep(3)
        probe = json.loads(in_sandbox(agent, PROBE).splitlines()[-1])
        ms = probe.pop("relay_ms")
        results["relay_ms"] = {"median": statistics.median(ms), "p95": ms[int(0.95 * len(ms)) - 1], "max": ms[-1]}
        results["egress"] = probe
        log(f"relay through tunnel: {results['relay_ms']}; egress: {probe}")
        log(f"dialer: {dialer.connections} routed, {dialer.failures} failed dials")

        thread.join()
        if "error" in tuft_box:
            raise tuft_box["error"]
        tuft, url, ready = tuft_box["value"]
        sandboxes.append(tuft)
        results["tuft_ready_s"] = ready
        timings = tinker_check(url, key)
        results["tinker_direct"] = timings
        log(f"tinker through TuFT's tunnel: {timings}")

        if args.park_minutes > 0:
            log(f"parking {args.park_minutes} min idle, then one request through the relay")
            time.sleep(args.park_minutes * 60)
            t = time.monotonic()
            after = in_sandbox(
                agent,
                f"import urllib.request; print(urllib.request.urlopen("
                f"'http://127.0.0.1:{TUFT_PORT}/after', timeout=60).read().decode())",
            )
            results["after_park"] = {"output": after, "seconds": time.monotonic() - t, "failed_dials": dialer.failures}
            log(f"after park: {results['after_park']}")
        dial_task.cancel()
        results["ok"] = True
    except Exception as error:  # noqa: BLE001
        results["ok"] = False
        results["error"] = repr(error)
        log(f"FAILED: {error!r}")
    finally:
        for sb in sandboxes:
            with contextlib.suppress(Exception):
                sb.terminate()
        log("sandboxes terminated")
        (out / "results.json").write_text(json.dumps(results, indent=2, default=str))
        (out / "run.log").write_text("\n".join(LOG) + "\n")
        log(f"written: {out}")


if __name__ == "__main__":
    main()
