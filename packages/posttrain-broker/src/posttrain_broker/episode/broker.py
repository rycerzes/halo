"""The trusted side of an episode: a metered TuFT proxy and the broker API, each on its own Unix socket.

The agent's sandbox has no network. Its `tinker` client reaches TuFT only through the proxy, which swaps the
sandbox's placeholder key for the real one, lets through only the endpoints a training script needs, and charges
optimizer steps, sampled sequences and new training runs against the episode budget. The broker API serves
`dev_eval` (aggregate dev scores, a fixed number of calls) and `submit`. The hidden split never leaves this
process.
"""

import contextlib
import json
import socketserver
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlsplit

import httpx

ALLOWED_TUFT_PATHS = frozenset(
    {
        "/api/v1/healthz",
        "/api/v1/get_server_capabilities",
        "/api/v1/client/config",
        "/api/v1/client/dynamic_config",
        "/api/v1/create_session",
        "/api/v1/session_heartbeat",
        "/api/v1/create_model",
        "/api/v1/create_sampling_session",
        "/api/v1/get_info",
        "/api/v1/asample",
        "/api/v1/forward",
        "/api/v1/forward_backward",
        "/api/v1/optim_step",
        "/api/v1/save_weights",
        "/api/v1/save_weights_for_sampler",
        "/api/v1/load_weights",
        "/api/v1/weights_info",
        "/api/v1/retrieve_future",
        "/api/v1/unload_model",
        "/api/v1/telemetry",
    }
)
# Read-only lookups whose path carries an id: `SamplingClient.get_tokenizer()` calls GET /api/v1/samplers/<id>.
ALLOWED_TUFT_GET_PREFIXES = ("/api/v1/samplers/",)


def tuft_path_allowed(method: str, path: str) -> bool:
    return path in ALLOWED_TUFT_PATHS or (method == "GET" and path.startswith(ALLOWED_TUFT_GET_PREFIXES))


_HOP_BY_HOP = frozenset(
    {"connection", "keep-alive", "transfer-encoding", "content-length", "content-encoding", "host", "x-api-key"}
)


@dataclass(frozen=True)
class Budget:
    """What one episode may spend on the inner service."""

    optim_steps: int = 60
    sampled_sequences: int = 20000
    training_runs: int = 8
    """New runs (`create_model`) only, a guard against abuse; resuming a saved run is not counted. The clock and the
    step and sample meters are the real budget, as in time-budgeted benchmarks."""
    dev_evals: int = 8
    wall_seconds: int = 1800


@dataclass
class Usage:
    optim_steps: int = 0
    sampled_sequences: int = 0
    training_runs: int = 0
    dev_evals: int = 0


class Meter:
    """Thread-safe usage counters checked against a `Budget`."""

    def __init__(self, budget: Budget):
        self.budget = budget
        self.usage = Usage()
        self.started = time.monotonic()
        self._lock = threading.Lock()

    def charge(self, kind: str, amount: int = 1) -> bool:
        """Add `amount` to `kind` if it fits in the budget; return whether it did."""
        with self._lock:
            used = getattr(self.usage, kind)
            if used + amount > getattr(self.budget, kind):
                return False
            setattr(self.usage, kind, used + amount)
            return True

    def has_room(self, kind: str) -> bool:
        with self._lock:
            return getattr(self.usage, kind) < getattr(self.budget, kind)

    def add(self, kind: str, amount: int) -> None:
        """Count usage that already happened (positive) or give back a charge that bought nothing (negative)."""
        with self._lock:
            setattr(self.usage, kind, max(0, getattr(self.usage, kind) + amount))

    def status(self) -> dict:
        with self._lock:
            used = asdict(self.usage)
        elapsed = int(time.monotonic() - self.started)
        remaining = {k: getattr(self.budget, k) - v for k, v in used.items()}
        remaining["wall_seconds"] = max(0, self.budget.wall_seconds - elapsed)
        return {"used": used, "remaining": remaining}


def _json_object(body: bytes) -> dict:
    try:
        value = json.loads(body or b"{}")
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def _metered(path: str, request: dict) -> tuple[str, int] | None:
    """What a request costs, charged before it is forwarded and given back if the server refuses it. New training
    runs are not here: they are counted when a run is actually created (`OwnedModels.record`), because a create that
    fails server-side is retried by the SDK and must not use up the budget."""
    if path == "/api/v1/optim_step":
        return "optim_steps", 1
    if path == "/api/v1/asample":
        try:
            return "sampled_sequences", max(1, int(request.get("num_samples", 1)))
        except (ValueError, TypeError):
            return "sampled_sequences", 1
    return None


class OwnedModels:
    """The training runs this episode created, learned from the model ids TuFT returns to it.

    Several episodes share one TuFT server, so a model id or `tinker://<model_id>/...` path from elsewhere (another
    episode's checkpoint, a guessed id) must not be trained, loaded, sampled, evaluated or submitted here.
    """

    def __init__(self) -> None:
        self._ids: set[str] = set()
        self._lock = threading.Lock()

    def add(self, model_id: str) -> None:
        with self._lock:
            self._ids.add(model_id)

    def record(self, path: str, request: dict, status: int, response: bytes) -> int:
        """Note the run ids a successful response creates: a `model_id` anywhere in its JSON (create_model's result
        comes back through retrieve_future), or the id a create-via-load names, which the tinker client derives
        as `<session_id>:train:<model_seq_id>` and no response repeats. Returns how many new runs `create_model`
        made, for the training-run meter: a new id in `create_model`'s own response (TuFT answers with a ready future
        that already names the run) or in a result that carries `"type": "create_model"`; an id already owned is not
        counted again."""
        if not 200 <= status < 300:
            return 0
        if path == "/api/v1/load_weights" and request.get("session_id") is not None:
            self.add(f"{request['session_id']}:train:{request.get('model_seq_id')}")
        created = 0
        creates = path == "/api/v1/create_model"

        def walk(value) -> None:
            nonlocal created
            if isinstance(value, dict):
                model_id = value.get("model_id")
                if isinstance(model_id, str) and model_id:
                    if (creates or value.get("type") == "create_model") and not self.owns_id(model_id):
                        created += 1
                    self.add(model_id)
                for key, item in value.items():
                    if key != "model_id":
                        walk(item)
            elif isinstance(value, list):
                for item in value:
                    walk(item)

        with contextlib.suppress(ValueError):
            walk(json.loads(response))
        return created

    def owns_id(self, model_id: str) -> bool:
        with self._lock:
            return model_id in self._ids

    def owns_path(self, path: str) -> bool:
        if not path.startswith("tinker://"):
            return False
        return self.owns_id(path.removeprefix("tinker://").split("/", 1)[0])


_NAMES_BASE_MODEL = (
    "/api/v1/create_model",
    "/api/v1/create_sampling_session",
    "/api/v1/load_weights",
    "/api/v1/asample",
)
_NAMES_WEIGHTS = ("/api/v1/load_weights", "/api/v1/create_sampling_session", "/api/v1/asample")


def tuft_refusal(path: str, request: dict, base_model: str, owned: OwnedModels) -> str | None:
    """Why a TuFT request must not pass, or None. Only the episode's base model and its own runs are usable.

    JSON bodies only: `forward_backward` goes as protobuf and is not read, so its model id is unchecked. The ids it
    could name are TuFT's uuid4 run ids, which an episode only learns for the runs it created.
    """
    model_id = request.get("model_id")
    if model_id is not None and not owned.owns_id(str(model_id)):
        return f"model {model_id} was not created in this episode"
    requested_base = request.get("base_model")
    if path in _NAMES_BASE_MODEL and (requested_base is not None and requested_base != base_model):
        return f"this episode trains {base_model} only, not {requested_base}"
    if path == "/api/v1/create_model" and requested_base is None:
        return f"create_model must name the base model {base_model}"
    if path in _NAMES_WEIGHTS:
        for field_name in ("path", "model_path"):
            weights = request.get(field_name)
            if weights is not None and not owned.owns_path(str(weights)):
                return f"{weights} is not a checkpoint of this episode"
    return None


class UnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True


class _JSONHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def address_string(self) -> str:
        return "sandbox"

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        pass

    def _body(self) -> bytes:
        length = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(length) if length else b""

    def _send(self, status: int, payload: dict | bytes, headers: dict | None = None) -> None:
        data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(status)
        for key, value in (headers or {"Content-Type": "application/json"}).items():
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def tuft_proxy_handler(
    tuft_url: str,
    api_key: str,
    meter: Meter,
    base_model: str,
    owned: OwnedModels,
    client: httpx.Client | None = None,
) -> type[BaseHTTPRequestHandler]:
    client = client or httpx.Client(base_url=tuft_url, timeout=httpx.Timeout(600.0, connect=30.0))

    class Handler(_JSONHandler):
        def _proxy(self) -> None:
            path = urlsplit(self.path).path
            body = self._body()
            if not tuft_path_allowed(self.command, path):
                self._send(403, {"error": "forbidden", "message": f"{path} is not available in this episode"})
                return
            request = _json_object(body)
            refusal = tuft_refusal(path, request, base_model, owned)
            if refusal is not None:
                self._send(403, {"error": "forbidden", "message": refusal})
                return
            charge = _metered(path, request)
            exhausted = charge[0] if charge is not None and not meter.charge(*charge) else None
            if path == "/api/v1/create_model" and not meter.has_room("training_runs"):
                exhausted = "training_runs"
            if exhausted is not None:
                self._send(
                    429,
                    {"error": "budget_exhausted", "message": f"no {exhausted} left in this episode"},
                    {"Content-Type": "application/json", "x-should-retry": "false"},
                )
                return
            headers = {k: v for k, v in self.headers.items() if k.lower() not in _HOP_BY_HOP}
            headers["X-API-Key"] = api_key
            try:
                response = client.request(self.command, self.path, content=body, headers=headers)
            except httpx.HTTPError as error:
                if charge is not None:
                    meter.add(charge[0], -charge[1])
                self._send(502, {"error": "upstream", "message": str(error)})
                return
            if charge is not None and response.status_code >= 400:
                meter.add(charge[0], -charge[1])  # refused: nothing was spent
            created = owned.record(path, request, response.status_code, response.content)
            if created:
                meter.add("training_runs", created)
            passed = {k: v for k, v in response.headers.items() if k.lower() not in _HOP_BY_HOP}
            self._send(response.status_code, response.content, passed)

        do_GET = do_POST = do_PUT = do_DELETE = _proxy  # noqa: N815

    return Handler


@dataclass
class Submission:
    sampler_path: str
    report: str
    at_seconds: float


@dataclass
class BrokerState:
    """What the broker API needs from the episode: the meter, how to score a sampler on dev, the base model the
    episode trains and the runs it has created."""

    meter: Meter
    dev_eval: Callable[[str], dict]
    base_model: str
    owned: OwnedModels = field(default_factory=OwnedModels)
    submissions: list[Submission] = field(default_factory=list)


def broker_handler(state: BrokerState) -> type[BaseHTTPRequestHandler]:
    class Handler(_JSONHandler):
        def do_GET(self) -> None:  # noqa: N802
            if urlsplit(self.path).path == "/status":
                self._send(200, state.meter.status())
            else:
                self._send(404, {"error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            path = urlsplit(self.path).path
            try:
                request = json.loads(self._body() or b"{}")
            except ValueError:
                self._send(400, {"error": "invalid_json"})
                return
            sampler_path = str(request.get("sampler_path", ""))
            if path in ("/dev_eval", "/submit") and not sampler_path.startswith("tinker://"):
                self._send(400, {"error": "invalid_argument", "message": "sampler_path must be a tinker:// path"})
                return
            if path in ("/dev_eval", "/submit") and not state.owned.owns_path(sampler_path):
                self._send(
                    403, {"error": "forbidden", "message": f"{sampler_path} is not a checkpoint of this episode"}
                )
                return
            if path == "/dev_eval":
                if not state.meter.charge("dev_evals"):
                    self._send(429, {"error": "budget_exhausted", "message": "no dev evaluations left"})
                    return
                try:
                    result = state.dev_eval(sampler_path)
                except Exception as error:  # the agent sees the failure as data
                    self._send(400, {"error": "eval_failed", "message": str(error)[:500]})
                    return
                self._send(200, {**result, **state.meter.status()})
            elif path == "/submit":
                started = state.meter.started
                state.submissions.append(
                    Submission(sampler_path, str(request.get("report", ""))[:20000], time.monotonic() - started)
                )
                self._send(200, {"submitted": sampler_path, "note": "the last submission before the end counts"})
            else:
                self._send(404, {"error": "not_found"})

    return Handler


class Servers:
    """Run the TuFT proxy and the broker API on Unix sockets in `socket_dir` until `close()`."""

    def __init__(
        self, socket_dir: Path, tuft_url: str, api_key: str, state: BrokerState, client: httpx.Client | None = None
    ):
        socket_dir.mkdir(parents=True, exist_ok=True)
        self.tuft_socket = socket_dir / "tuft.sock"
        self.broker_socket = socket_dir / "broker.sock"
        for path in (self.tuft_socket, self.broker_socket):
            path.unlink(missing_ok=True)
        self._servers = [
            UnixHTTPServer(
                str(self.tuft_socket),
                tuft_proxy_handler(tuft_url, api_key, state.meter, state.base_model, state.owned, client),
            ),
            UnixHTTPServer(str(self.broker_socket), broker_handler(state)),
        ]
        for path in (self.tuft_socket, self.broker_socket):
            path.chmod(0o666)
        self._threads = [threading.Thread(target=s.serve_forever, daemon=True) for s in self._servers]
        for thread in self._threads:
            thread.start()

    def close(self) -> None:
        for server in self._servers:
            server.shutdown()
            server.server_close()
        for path in (self.tuft_socket, self.broker_socket):
            path.unlink(missing_ok=True)
