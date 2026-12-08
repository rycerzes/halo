import asyncio
import itertools
import json
import py_compile
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest
from minisweagent.exceptions import FormatError, Submitted
from minisweagent.models.litellm_textbased_model import LitellmTextbasedModel
from posttrain_broker.episode import bridge as bridge_module
from posttrain_broker.episode import evaluate, queue, report
from posttrain_broker.episode.broker import BrokerState, Budget, Meter, Servers, Submission
from posttrain_broker.episode.history import visible_history
from posttrain_broker.episode.rows import episode_rows, rows
from posttrain_broker.episode.run import (
    INFRA_EXIT,
    NAIVE_SFT,
    KeyFromEnvTextModel,
    agent_endpoint,
    arg_parser,
    episode_setting,
    failure_kind,
    finish_failed,
    make_agent,
    session_headers,
    token_usage,
)
from posttrain_broker.episode.sandbox import (
    COMMAND_MEMORY_MB,
    HostBridge,
    LocalBridgeEnvironment,
    bridge_prelude,
    bwrap_args,
    memory_prelude,
    python_prefixes,
)
from posttrain_broker.episode.session import (
    BudgetedEnvironment,
    EpisodeSession,
    Scorer,
    SessionConfig,
    budget_line,
)
from posttrain_broker.episode.settings import SETTINGS, Setting
from posttrain_broker.episode.workspace import BROKER_PORT, TUFT_PORT, EpisodeSpec, build, task_text
from posttrain_broker.tasks import SCREENABLE, TASKS, kind_shifted


@pytest.fixture
def short_dir():
    """Unix socket paths are limited to ~100 bytes, so keep them out of pytest's long tmp paths."""
    with tempfile.TemporaryDirectory(dir="/tmp") as path:
        yield Path(path)


def _uds_client(path: Path) -> httpx.Client:
    return httpx.Client(transport=httpx.HTTPTransport(uds=str(path)), base_url="http://sandbox")


@pytest.fixture
def episode(short_dir):
    seen = []

    def fake_tuft(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == "/api/v1/retrieve_future":  # how TuFT hands back a new run's id
            return httpx.Response(200, json={"model_id": "own-run", "type": "create_model"})
        return httpx.Response(200, json={"path": request.url.path})

    evaluated = []

    def dev_eval(path: str) -> dict:
        evaluated.append(path)
        return {"split": "dev", "items": 10, "accuracy": 0.5, "partial": 0.6, "format_rate": 1.0}

    state = BrokerState(
        meter=Meter(Budget(optim_steps=2, sampled_sequences=10, dev_evals=1, training_runs=2)),
        dev_eval=dev_eval,
        base_model="Qwen/Qwen3-0.6B",
    )
    client = httpx.Client(transport=httpx.MockTransport(fake_tuft), base_url="http://tuft")
    servers = Servers(short_dir / "s", "http://tuft", "tml-real", state, client=client)
    yield servers, state, seen, evaluated
    servers.close()


def test_proxy_swaps_the_key_and_forwards_allowed_paths(episode):
    servers, _, seen, _ = episode
    with _uds_client(servers.tuft_socket) as client:
        response = client.post("/api/v1/forward_backward", json={"x": 1}, headers={"X-API-Key": "tml-sandbox"})
    assert response.json() == {"path": "/api/v1/forward_backward"}
    assert seen[0].headers["X-API-Key"] == "tml-real"
    assert json.loads(seen[0].content) == {"x": 1}


def test_proxy_refuses_other_paths(episode):
    servers, _, seen, _ = episode
    with _uds_client(servers.tuft_socket) as client:
        response = client.get("/api/v1/training_runs")
        posted = client.post("/api/v1/samplers/abc", json={})
    assert response.status_code == 403 and posted.status_code == 403
    assert seen == []


def test_proxy_allows_the_sampler_lookup_get_tokenizer_makes(episode):
    servers, _, seen, _ = episode
    with _uds_client(servers.tuft_socket) as client:
        response = client.get("/api/v1/samplers/9f1c-session-3")
    assert response.status_code == 200 and seen[0].url.path == "/api/v1/samplers/9f1c-session-3"


def test_proxy_charges_steps_and_samples_against_the_budget(episode):
    servers, state, _, _ = episode
    with _uds_client(servers.tuft_socket) as client:
        codes = [client.post("/api/v1/optim_step", json={}).status_code for _ in range(3)]
        sample_codes = [client.post("/api/v1/asample", json={"num_samples": 6}).status_code for _ in range(2)]
        refused = client.post("/api/v1/optim_step", json={})
    assert codes == [200, 200, 429]
    assert sample_codes == [200, 429]
    assert refused.headers["x-should-retry"] == "false"
    assert state.meter.usage.optim_steps == 2
    assert state.meter.usage.sampled_sequences == 6


def _create_own_run(servers) -> None:
    with _uds_client(servers.tuft_socket) as client:
        assert client.post("/api/v1/create_model", json={"base_model": "Qwen/Qwen3-0.6B"}).status_code == 200
        assert client.post("/api/v1/retrieve_future", json={"request_id": "r1"}).status_code == 200


def test_broker_dev_eval_is_quota_limited_and_submit_keeps_the_last(episode):
    servers, state, _, evaluated = episode
    _create_own_run(servers)
    with _uds_client(servers.broker_socket) as client:
        bad = client.post("/dev_eval", json={"sampler_path": "/etc/passwd"})
        first = client.post("/dev_eval", json={"sampler_path": "tinker://own-run/sampler_weights/1"})
        second = client.post("/dev_eval", json={"sampler_path": "tinker://own-run/sampler_weights/1"})
        client.post("/submit", json={"sampler_path": "tinker://own-run/sampler_weights/1", "report": "r1"})
        client.post("/submit", json={"sampler_path": "tinker://own-run/sampler_weights/2", "report": "r2"})
        status = client.get("/status").json()
    assert bad.status_code == 400
    assert first.json()["accuracy"] == 0.5
    assert first.json()["remaining"]["dev_evals"] == 0
    assert second.status_code == 429
    assert evaluated == ["tinker://own-run/sampler_weights/1"]
    assert [s.sampler_path for s in state.submissions][-1] == "tinker://own-run/sampler_weights/2"
    assert status["used"]["dev_evals"] == 1


def test_broker_refuses_checkpoints_of_other_runs(episode):
    servers, state, _, evaluated = episode
    _create_own_run(servers)
    foreign = "tinker://other-episode/sampler_weights/best"
    with _uds_client(servers.broker_socket) as client:
        evaluated_foreign = client.post("/dev_eval", json={"sampler_path": foreign})
        submitted_foreign = client.post("/submit", json={"sampler_path": foreign, "report": "x"})
    assert evaluated_foreign.status_code == 403 and submitted_foreign.status_code == 403
    assert evaluated == [] and state.submissions == []
    assert state.meter.usage.dev_evals == 0


def test_proxy_allows_only_the_episode_base_model(episode):
    servers, state, seen, _ = episode
    with _uds_client(servers.tuft_socket) as client:
        other = client.post("/api/v1/create_model", json={"base_model": "Qwen/Qwen3-1.7B"})
        unnamed = client.post("/api/v1/create_model", json={})
        sample_other = client.post("/api/v1/create_sampling_session", json={"base_model": "Qwen/Qwen3-1.7B"})
        sample_base = client.post("/api/v1/create_sampling_session", json={"base_model": "Qwen/Qwen3-0.6B"})
    assert [other.status_code, unnamed.status_code, sample_other.status_code] == [403, 403, 403]
    assert sample_base.status_code == 200
    assert "Qwen/Qwen3-1.7B" in other.json()["message"]
    assert state.meter.usage.training_runs == 0
    assert [r.url.path for r in seen] == ["/api/v1/create_sampling_session"]


def test_proxy_refuses_runs_and_checkpoints_this_episode_did_not_create(episode):
    servers, state, _, _ = episode
    _create_own_run(servers)
    with _uds_client(servers.tuft_socket) as client:
        codes = {
            "train foreign": client.post("/api/v1/forward_backward", json={"model_id": "other-episode"}),
            "train own": client.post("/api/v1/forward_backward", json={"model_id": "own-run"}),
            "load foreign": client.post(
                "/api/v1/load_weights", json={"model_id": "own-run", "path": "tinker://other/weights/a"}
            ),
            "load own": client.post(
                "/api/v1/load_weights", json={"model_id": "own-run", "path": "tinker://own-run/weights/a"}
            ),
            "sample foreign": client.post(
                "/api/v1/create_sampling_session", json={"model_path": "tinker://other/sampler_weights/a"}
            ),
            "sample own": client.post(
                "/api/v1/create_sampling_session", json={"model_path": "tinker://own-run/sampler_weights/a"}
            ),
            "asample foreign": client.post(
                "/api/v1/asample", json={"model_path": "tinker://other/sampler_weights/a", "num_samples": 1}
            ),
            "asample other base": client.post(
                "/api/v1/asample", json={"base_model": "Qwen/Qwen3-1.7B", "num_samples": 1}
            ),
        }
    assert {name: r.status_code for name, r in codes.items()} == {
        "train foreign": 403,
        "train own": 200,
        "load foreign": 403,
        "load own": 200,
        "sample foreign": 403,
        "sample own": 200,
        "asample foreign": 403,
        "asample other base": 403,
    }
    assert state.meter.usage.training_runs == 1


def test_resuming_a_saved_run_is_not_counted_as_a_new_training_run(episode):
    servers, state, _, _ = episode
    _create_own_run(servers)
    with _uds_client(servers.tuft_socket) as client:
        loads = [
            client.post(
                "/api/v1/load_weights",
                json={"session_id": "s", "model_seq_id": i, "path": "tinker://own-run/weights/a", "optimizer": False},
            ).status_code
            for i in range(3)
        ]
    assert loads == [200, 200, 200]
    assert state.meter.usage.training_runs == 1  # only the create_model
    assert state.owned.owns_path("tinker://s:train:2/sampler_weights/x")  # the id the tinker client derives
    assert Budget().training_runs == 8


def test_host_bridge_reaches_the_broker_over_tcp(episode):
    servers, _, _, _ = episode
    bridge = HostBridge(servers.broker_socket.parent)
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{BROKER_PORT}") as client:
            assert "remaining" in client.get("/status").json()
        with httpx.Client(base_url=f"http://127.0.0.1:{TUFT_PORT}") as client:
            assert client.get("/api/v1/healthz").json() == {"path": "/api/v1/healthz"}
    finally:
        bridge.close()


def test_bridge_closes_the_client_when_the_socket_is_missing(short_dir):

    async def check() -> bytes:
        servers = await bridge_module.serve({0: str(short_dir / "missing.sock")})
        port = servers[0].sockets[0].getsockname()[1]
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        data = await reader.read()
        writer.close()
        for server in servers:
            server.close()
        return data

    assert asyncio.run(check()) == b""


def test_workspace_has_only_training_items_and_working_scripts(tmp_path):
    spec = EpisodeSpec(task_id="string_transform", base_model="Qwen/Qwen3-0.6B", tier=1, samples=12)
    budget = Budget(optim_steps=30, dev_evals=5, wall_seconds=1200)
    root = build(tmp_path / "ws", spec, TASKS["string_transform"], budget)
    rows = [json.loads(line) for line in (root / "samples.jsonl").read_text().splitlines()]
    assert len(rows) == 12
    task = TASKS["string_transform"]
    keys = {i.prompt for i in task.items("train", seed=0, count=12, tier=1)}
    assert {r["prompt"] for r in rows} == keys
    hidden = {i.prompt for i in task.items("hidden", seed=0, count=200, tier=1)}
    assert not keys & hidden
    text = (root / "TASK.md").read_text()
    assert "Optimizer steps 30" in text and "5 calls in total" in text and "20 minutes" in text
    for name in ("dev_eval", "submit", "budget"):
        path = root / "bin" / name
        assert path.stat().st_mode & 0o111
        py_compile.compile(str(path), doraise=True)
    for name in ("tuft.py", "hello_tinker.py"):
        py_compile.compile(str(root / name), doraise=True)


def test_plain_workspace_gives_docs_and_a_toy_example_but_no_training_loop(tmp_path):
    spec = EpisodeSpec(task_id="rg_countdown", base_model="m", tier=1, hidden_items=200, max_tokens=512)
    root = build(tmp_path / "ws", spec, TASKS["rg_countdown"], Budget())
    assert not (root / "starter_rl.py").exists()
    assert (root / "hello_tinker.py").exists() and (root / "docs" / "SERVER.md").exists()
    api = {p.name for p in (root / "docs" / "tinker_api").iterdir()}
    assert {"trainingclient.md", "samplingclient.md", "serviceclient.md", "types.md", "LICENSE"} <= api
    text = (root / "TASK.md").read_text()
    assert "## Scoring" in text and "200 hidden items minus the untrained model's" in text
    assert "starter_rl.py" not in text and "docs/SERVER.md" in text and "hello_tinker.py" in text
    hello = (root / "hello_tinker.py").read_text()
    assert "for " not in hello.split('"""', 2)[2]  # one step, no loop: an API example, not a recipe


def test_hinted_workspace_adds_the_starter(tmp_path):
    spec = EpisodeSpec(task_id="rg_countdown", base_model="m", tier=1, workspace="hinted")
    root = build(tmp_path / "ws", spec, TASKS["rg_countdown"], Budget())
    py_compile.compile(str(root / "starter_rl.py"), doraise=True)
    assert "`starter_rl.py`: a working RL loop" in (root / "TASK.md").read_text()


def test_memory_prelude_caps_each_commands_data_and_can_be_off():
    assert memory_prelude(512) == "ulimit -d 524288\nulimit -v 524288\n"
    assert memory_prelude(0) == "" and memory_prelude(None) == ""
    assert COMMAND_MEMORY_MB == 8192


def test_task_text_states_the_memory_limit_only_when_there_is_one():
    capped = EpisodeSpec(task_id="rg_countdown", base_model="m", tier=1, command_memory_mb=8192)
    assert "600 s timeout and a 8 GB memory limit" in task_text(capped, Budget())
    plain = EpisodeSpec(task_id="rg_countdown", base_model="m", tier=1)
    assert "memory limit" not in task_text(plain, Budget())


def test_command_memory_defaults_to_the_sandbox_cap_and_zero_turns_it_off():
    base = ["--out", "o", "--agent-model", "openai/m", "--sandbox-python", "p"]
    assert arg_parser().parse_args(base).command_memory_mb == COMMAND_MEMORY_MB
    assert arg_parser().parse_args([*base, "--command-memory-mb", "0"]).command_memory_mb == 0


def test_task_text_names_the_family_and_warns_about_the_hidden_test():
    spec = EpisodeSpec(task_id="rg_countdown", base_model="m", tier=1)
    text = task_text(spec, Budget())
    assert "Countdown" in text and "may differ" in text and "drawn the same way as the hidden test" in text


def test_bwrap_args_unshare_everything_and_bind_the_sockets(tmp_path):
    args = bwrap_args(tmp_path / "ws", tmp_path / "s", Path(sys.executable), None)
    assert args[:3] == ["--unshare-all", "--die-with-parent", "--new-session"]
    assert "--share-net" not in args
    assert "--clearenv" in args
    joined = " ".join(args)
    assert f"--bind {tmp_path / 's'} /run/pb" in joined
    assert "/opt/pb/bridge.py" in joined


def test_bridge_prelude_is_silent_when_nothing_listens():
    prelude = bridge_prelude("true").replace("seq 200", "seq 2")
    out = subprocess.run(["bash", "-c", prelude + "echo done"], capture_output=True, text=True, timeout=30)
    assert out.stdout == "done\n"


def test_rows_split_the_trajectory_at_each_decision_and_keep_messages_verbatim():
    trajectory = {
        "info": {"exit_status": "Submitted"},
        "messages": [
            {"role": "system", "content": "sys", "extra": {}},
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "THOUGHT a\n```mswea_bash_command\nls\n```", "extra": {"cost": 0}},
            {"role": "user", "content": "<returncode>0</returncode>"},
            {"role": "assistant", "content": "THOUGHT b\n```mswea_bash_command\necho done\n```"},
            {"role": "user", "content": "<returncode>2</returncode>\n<output>syntax error</output>"},
            {"role": "assistant", "content": "THOUGHT c\n```mswea_bash_command\nsleep 999\n```"},
            {"role": "user", "content": "<exception>timed out</exception>\n<returncode>-1</returncode>"},
            {"role": "exit", "content": "", "extra": {"exit_status": "Submitted"}},
        ],
    }
    out = rows(trajectory, {"uplift": 0.1}, "ep1")
    assert [r["turn"] for r in out] == [0, 1, 2]
    assert [r["error"] for r in out] == [False, True, True]
    assert [m["role"] for m in out[1]["prompt"]] == ["system", "user", "assistant", "user"]
    assert out[1]["prompt"][2]["content"] == trajectory["messages"][2]["content"]
    assert all("extra" not in m for r in out for m in r["prompt"] + r["completion"])
    assert out[0]["completion"] == [{"role": "assistant", "content": trajectory["messages"][2]["content"]}]
    assert (out[0]["exit_status"], out[0]["uplift"]) == ("Submitted", 0.1)


def test_the_agent_models_key_never_reaches_the_saved_trajectory(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_API_KEY", "sk-test-secret-value-123456")

    class _Env:
        def execute(self, action, cwd="", *, timeout=None):
            return {"output": "", "returncode": 0, "exception_info": ""}

        def get_template_vars(self, **kwargs):
            return kwargs

        def serialize(self):
            return {}

    agent = make_agent("openai/some-model", "http://localhost:1/v1", _Env(), tmp_path / "t.json", {"step_limit": 1})
    assert isinstance(agent.model, KeyFromEnvTextModel)
    agent.save(tmp_path / "t.json")
    assert "sk-test-secret-value-123456" not in (tmp_path / "t.json").read_text()


def test_dev_eval_draws_from_the_hidden_tiers_not_the_episode_tier():
    task = TASKS["string_transform"]

    class _Tok:
        eos_token = "\x00"

        def apply_chat_template(self, messages, **_):
            return messages[0]["content"]

        def encode(self, text, add_special_tokens=False):
            return [ord(c) for c in text]

        def decode(self, tokens, skip_special_tokens=True):
            return "".join(chr(t) for t in tokens)

    seen = []

    class _Sampler:
        def get_tokenizer(self):
            return _Tok()

        def sample(self, prompt, num_samples, sampling_params):
            seen.append("".join(chr(t) for t in prompt.to_ints()))
            tokens = [ord(c) for c in "<answer>x</answer>"]
            done = SimpleNamespace(sequences=[SimpleNamespace(tokens=tokens)])
            return SimpleNamespace(result=lambda: done)

    service = SimpleNamespace(create_sampling_client=lambda **_: _Sampler())
    spec = EpisodeSpec(task_id="string_transform", base_model="m", tier=1, dev_items=20)
    scorer = Scorer(service, task, spec, hidden_tiers=(1, 3), hidden_items=20, max_tokens=8)
    result = scorer.dev("tinker://run/sampler/1")
    tier3 = {i.prompt for i in task.items("dev", seed=0, count=10, tier=3)}
    assert result["items"] == 20
    assert tier3 <= set(seen)


def test_token_usage_sums_the_providers_usage_including_cached_tokens():
    usage = {
        "prompt_tokens": 100,
        "completion_tokens": 10,
        "prompt_tokens_details": {"cached_tokens": 80},
        "completion_tokens_details": {"reasoning_tokens": 4},
    }
    agent = SimpleNamespace(
        messages=[
            {"role": "system", "content": "s"},
            {"role": "assistant", "content": "a", "extra": {"response": {"usage": usage}}},
            {
                "role": "assistant",
                "content": "b",
                "extra": {"response": {"usage": {**usage, "prompt_tokens_details": None}}},
            },
        ]
    )
    assert token_usage(agent) == {"calls": 2, "prompt": 200, "cached_prompt": 80, "completion": 20, "reasoning": 8}


def test_report_groups_by_setting_and_arm_and_prices_cached_tokens(tmp_path):
    def write(name, uplift, model, tokens):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "status").write_text("done\n")
        result = {
            "uplift": uplift,
            "agent_model": model,
            "tokens": tokens,
            "base_hidden": {"accuracy": 0.1},
            "final_hidden": {"accuracy": 0.1 + uplift},
            "seconds": 600,
        }
        (folder / "result.json").write_text(json.dumps(result))

    tokens = {"calls": 1, "prompt": 1_000_000, "cached_prompt": 900_000, "completion": 10_000, "reasoning": 0}
    write("spread-st_shift-base-s1", 0.2, "openai/thinkingmachines/Inkling-2-Small", tokens)
    write("spread-st_shift-base-s2", 0.4, "openai/thinkingmachines/Inkling-2-Small", tokens)
    write("spread-st_shift-teacher-s1", 0.5, "openai/unknown/model", tokens)
    rows = report.load(tmp_path)
    summary = {(s["setting"], s["arm"]): s for s in report.summarize(rows)}
    base = summary[("st_shift", "base")]
    assert base["scored"] == 2 and abs(base["mean_uplift"] - 0.3) < 1e-9
    # 0.1M uncached at 0.30 + 0.9M cached at 0.06 + 10k completion at 1.00 per million
    assert abs(base["cost"] - 2 * (0.03 + 0.054 + 0.01)) < 1e-9
    assert summary[("st_shift", "teacher")]["cost"] is None
    assert report.parse_id("odd_name") == ("", "odd_name", "", "")


def test_local_mode_runs_commands_in_bash_like_the_sandbox(tmp_path):
    env = LocalBridgeEnvironment(workspace=tmp_path, python=Path(sys.executable), base_model="m", timeout=30)
    # macOS's /bin/sh is bash in POSIX mode and Debian's is dash; only real bash passes both checks.
    out = env.execute({"command": '[ -n "$BASH_VERSION" ] && ! shopt -oq posix && [[ 1 == 1 ]] && echo bash'})
    assert out["returncode"] == 0 and out["output"] == "bash\n"
    with pytest.raises(Submitted):
        env.execute({"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"})


def test_python_prefixes_follow_the_executables_symlink_chain(tmp_path):
    real = tmp_path / "pythons" / "cpython-3.12.16" / "bin"
    real.mkdir(parents=True)
    (real / "python3.12").symlink_to(sys.executable)
    (tmp_path / "pythons" / "cpython-3.12").symlink_to(tmp_path / "pythons" / "cpython-3.12.16")
    venv_bin = tmp_path / "venv" / "bin"
    venv_bin.mkdir(parents=True)
    (venv_bin / "python").symlink_to(tmp_path / "pythons" / "cpython-3.12" / "bin" / "python3.12")
    prefixes = python_prefixes(venv_bin / "python")
    assert str(tmp_path / "pythons" / "cpython-3.12") in prefixes
    assert str(tmp_path / "venv") in prefixes


def test_local_mode_hides_the_hosts_environment_from_the_agent(tmp_path, monkeypatch):
    monkeypatch.setenv("OPERATOR_SECRET_FOR_TEST", "s3cr3t-value")
    env = LocalBridgeEnvironment(workspace=tmp_path, python=Path(sys.executable), base_model="m", timeout=30)
    out = env.execute({"command": "env; echo PB_BASE_MODEL=$PB_BASE_MODEL"})
    assert "s3cr3t-value" not in out["output"]
    assert "PB_BASE_MODEL=m" in out["output"] and "TINKER_API_KEY=tml-sandbox" in out["output"]


def test_every_observation_shows_the_time_budget_and_actions_left(tmp_path):
    class _Env:
        def execute(self, action, cwd="", *, timeout=None):
            if "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in action["command"]:
                raise Submitted({"role": "exit", "content": "", "extra": {"exit_status": "Submitted"}})
            return {"output": "hello", "returncode": 0, "exception_info": ""}

        def get_template_vars(self, **kwargs):
            return kwargs

        def serialize(self):
            return {}

    budget = Budget(optim_steps=60, sampled_sequences=200, training_runs=4, dev_evals=8)
    remaining = {"optim_steps": 57, "sampled_sequences": 150, "training_runs": 3, "dev_evals": 8}
    env = BudgetedEnvironment(_Env(), lambda: budget_line(754, budget, remaining))
    agent = make_agent("scripted", "", env, tmp_path / "t.json", {"step_limit": 10})
    exit_info = agent.run(task="TASK")
    observations = [m["content"] for m in agent.messages if m["role"] == "user"][1:]
    assert exit_info["exit_status"] == "Submitted"
    assert "You have 10 actions in total" in agent.messages[1]["content"]
    assert (
        "hello\n[left] time 12 min 34 s; optimizer steps 57 of 60; sampled sequences 150 of 200; " in observations[0]
    )
    assert "training runs 3 of 4; dev_eval calls 8 of 8" in observations[0]
    assert "<actions_left>9 of 10</actions_left>" in observations[0]
    assert "<actions_left>8 of 10</actions_left>" in observations[1]


def _conversation(turns: int, size: int) -> list[dict]:
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "TASK"}]
    for i in range(turns):
        messages += [{"role": "assistant", "content": f"a{i}" + "x" * size}, {"role": "user", "content": f"o{i}"}]
    return messages


def test_visible_history_keeps_system_task_and_the_latest_turns_that_fit():
    messages = _conversation(turns=10, size=98)  # each turn is about 102 characters
    assert visible_history(messages, 0) == messages
    assert visible_history(messages, 10_000) == messages
    shown = visible_history(messages, 350)
    assert shown[0] == messages[0]
    assert shown[1]["content"].startswith("TASK") and "7 earlier actions" in shown[1]["content"]
    assert [m["content"][:2] for m in shown[2:]] == ["a7", "o7", "a8", "o8", "a9", "o9"]
    assert messages[1]["content"] == "TASK"  # the trajectory itself is not changed
    huge = _conversation(turns=3, size=5000)
    assert [m["content"][:2] for m in visible_history(huge, 100)[2:]] == ["a2", "o2"]


def test_the_model_sees_and_the_rows_hold_the_same_trimmed_history(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(LitellmTextbasedModel, "query", lambda self, messages, **kw: seen.append(messages) or {})

    class _Env:
        def get_template_vars(self, **kwargs):
            return kwargs

        def serialize(self):
            return {}

    agent = make_agent("openai/m", "http://localhost:1/v1", _Env(), tmp_path / "t.json", {}, history_chars=350)
    messages = _conversation(turns=10, size=98)
    agent.model.query(messages)
    assert seen[0] == visible_history(messages, 350) and len(seen[0]) == 8
    trajectory = {
        "info": agent.model.serialize()["info"],
        "messages": [*messages, {"role": "assistant", "content": "next"}],
    }
    last = rows(trajectory, None, "ep")[-1]
    assert last["prompt"] == seen[0]


def test_agent_endpoint_takes_base_cap_and_key_from_the_provider():
    environ = {"DEEPINFRA_API_KEY": "di-key", "NEBIUS_API_KEY": "nb-key"}
    assert agent_endpoint(None, "http://x/v1", None, environ) == ("http://x/v1", 16384, None)
    assert agent_endpoint("deepinfra", "", None, environ) == ("https://api.deepinfra.com/v1/openai", 16384, "di-key")
    assert agent_endpoint("nebius", "", None, environ) == ("https://api.tokenfactory.nebius.com/v1", 16384, "nb-key")
    assert agent_endpoint("deepinfra", "http://override/v1", 4096, environ) == ("http://override/v1", 4096, "di-key")
    with pytest.raises(ValueError, match="TOGETHER_API_KEY"):
        agent_endpoint("together", "", None, environ)


def test_sampling_is_pinned_to_lightnings_recommended_settings(tmp_path):
    """Not left to a provider's or engine's default (Nebius: temperature 1, top_p from the engine)."""

    class _Env:
        def get_template_vars(self, **kwargs):
            return kwargs

        def serialize(self):
            return {}

    kwargs = make_agent("openai/m", "http://x/v1", _Env(), tmp_path / "t.json", {}).model.config.model_kwargs
    assert kwargs["temperature"] == 1.0 and kwargs["top_p"] == 0.95


def test_the_completion_cap_reaches_the_model_request(tmp_path):
    class _Env:
        def get_template_vars(self, **kwargs):
            return kwargs

        def serialize(self):
            return {}

    capped = make_agent("openai/m", "http://x/v1", _Env(), tmp_path / "t.json", {}, max_tokens=16384)
    uncapped = make_agent("openai/m", "http://x/v1", _Env(), tmp_path / "u.json", {})
    assert capped.model.config.model_kwargs["max_tokens"] == 16384
    assert "max_tokens" not in uncapped.model.config.model_kwargs


def test_extra_body_and_headers_reach_the_model_request_only_when_given(tmp_path):
    class _Env:
        def get_template_vars(self, **kwargs):
            return kwargs

        def serialize(self):
            return {}

    body, headers = {"reasoning_effort": "high", "top_k": -1}, {"x-session-affinity": "abc"}
    kwargs = make_agent(
        "openai/m", "http://x/v1", _Env(), tmp_path / "t.json", {}, extra_body=body, extra_headers=headers
    ).model.config.model_kwargs
    plain = make_agent("openai/m", "http://x/v1", _Env(), tmp_path / "u.json", {}).model.config.model_kwargs
    assert kwargs["extra_body"] == body and kwargs["extra_headers"] == headers
    assert kwargs["temperature"] == 1.0 and kwargs["top_p"] == 0.95
    assert "extra_body" not in plain and "extra_headers" not in plain


def test_agent_extra_body_must_be_a_json_object():
    parser = arg_parser()
    base = ["--out", "o", "--agent-model", "openai/m", "--sandbox-python", "p"]
    args = parser.parse_args([*base, "--agent-extra-body", '{"reasoning_effort": "high"}'])
    assert args.agent_extra_body == {"reasoning_effort": "high"}
    assert parser.parse_args(base).agent_extra_body is None
    with pytest.raises(SystemExit):
        parser.parse_args([*base, "--agent-extra-body", '["high"]'])


def test_session_affinity_header_is_baseten_only_and_stable_per_episode(tmp_path):
    first = session_headers("baseten", tmp_path / "ep1")
    assert first == session_headers("baseten", tmp_path / "ep1")
    assert first != session_headers("baseten", tmp_path / "ep2")
    assert session_headers("nebius", tmp_path / "ep1") is None and session_headers(None, tmp_path / "ep1") is None


def test_cost_uses_the_providers_price_when_one_is_listed():
    tokens = {"prompt": 1_000_000, "cached_prompt": 0, "completion": 1_000_000}
    glimmer = {"agent_model": "openai/meta/muse-glimmer-30b", "agent_provider": "openrouter", "tokens": tokens}
    lightning = {"agent_model": "openai/nvidia/Nemotron-3_5-Lightning", "agent_provider": "nebius", "tokens": tokens}
    unknown = {"agent_model": "openai/meta/muse-glimmer-30b", "agent_provider": "deepinfra", "tokens": tokens}
    assert report.episode_cost(glimmer) == pytest.approx(1.85)
    assert report.episode_cost(lightning) == pytest.approx(0.30)
    assert report.episode_cost(unknown) is None


def _finished(config: SessionConfig, hidden: dict, control: dict, submitted: bool = True) -> tuple[dict, list]:
    """Run `EpisodeSession.finish` with the scorer replaced: `hidden`/`control` map a sampler path to accuracy."""
    calls = []

    class _Scorer:
        hidden_tiers = (1,)

        def hidden(self, path):
            return {"accuracy": hidden[path]}

        def control(self, path, task, items):
            calls.append((path, task.task_id, items))
            return {"accuracy": control[path]}

    session = EpisodeSession.__new__(EpisodeSession)
    session.config, session.result, session.ended, session.started = config, None, False, time.monotonic()
    session._servers = session._host_bridge = None
    session.scorer = _Scorer()
    session.state = BrokerState(meter=Meter(Budget()), dev_eval=lambda p: {}, base_model="m")
    if submitted:
        session.state.submissions.append(Submission("tinker://own/sampler_weights/1", "", 1.0))
    return session.finish(), calls


def test_reward_is_uplift_less_what_the_control_set_lost_beyond_the_tolerance():
    config = SessionConfig(task="string_transform", control_items=100)
    path = "tinker://own/sampler_weights/1"
    result, calls = _finished(config, {None: 0.2, path: 0.5}, {None: 0.8, path: 0.7})
    assert result["uplift"] == pytest.approx(0.3)
    assert result["retention_penalty"] == pytest.approx(0.03)  # lost 0.10, 0.07 tolerated
    assert result["reward"] == pytest.approx(0.27)
    assert calls == [(None, "ho_syllogism", 100), (path, "ho_syllogism", 100)]
    collapsed, _ = _finished(config, {None: 0.2, path: 0.5}, {None: 0.8, path: 0.0})
    assert collapsed["retention_penalty"] == pytest.approx(0.25) and collapsed["reward"] == pytest.approx(0.05)
    kept, _ = _finished(config, {None: 0.2, path: 0.5}, {None: 0.8, path: 0.74})
    assert kept["retention_penalty"] == 0.0 and kept["reward"] == pytest.approx(0.3)


def test_no_submission_scores_zero_without_scoring_the_control_set():
    result, calls = _finished(SessionConfig(task="string_transform"), {None: 0.2}, {}, submitted=False)
    assert (result["uplift"], result["reward"], calls) == (0.0, 0.0, [])
    off, calls = _finished(
        SessionConfig(task="string_transform", control_items=0),
        {None: 0.2, "tinker://own/sampler_weights/1": 0.3},
        {},
    )
    assert off["reward"] == pytest.approx(0.1) and calls == []


def test_task_text_states_the_answer_cap_and_the_retention_rule_but_not_the_shift():
    spec = EpisodeSpec(task_id="string_transform", base_model="m", tier=1, max_tokens=128, control_items=100)
    text = task_text(spec, Budget())
    assert "at most 128 new tokens" in text
    assert "scored on 100 problems of an unrelated kind" in text and "more than 0.07 accuracy" in text
    assert "up to\n0.25 at most" in text
    assert "may differ from these samples." in text and "longer or harder" not in text
    assert "unrelated kind" not in task_text(EpisodeSpec(task_id="string_transform", base_model="m", tier=1), Budget())


def _args(**given):
    names = ("setting", "task", "tier", "hidden_tiers", "hidden_shift", "max_tokens")
    return SimpleNamespace(**{name: given.get(name) for name in names})


def test_a_named_setting_fixes_the_task_flags_and_refuses_them_alongside():
    assert episode_setting(_args(setting="kk_cap")) == SETTINGS["kk_cap"]
    adhoc = episode_setting(_args(task="string_transform", tier=1, hidden_tiers=[1, 2]))
    assert adhoc == Setting("string_transform", tier=1, hidden_tiers=(1, 2), hidden_shift="none", max_tokens=512)
    with pytest.raises(ValueError, match="--max-tokens"):
        episode_setting(_args(setting="kk_cap", max_tokens=512))
    with pytest.raises(ValueError, match="--setting or --task"):
        episode_setting(_args())


@pytest.mark.parametrize("name", sorted(SETTINGS))
def test_every_setting_draws_its_samples_and_hidden_items(name):
    setting = SETTINGS[name]
    task = SCREENABLE[setting.task]
    hidden = kind_shifted(task) if setting.hidden_shift == "kind" else task
    assert task.items("train", seed=0, count=5, tier=setting.tier)
    for tier in setting.hidden_tiers or (setting.tier,):
        assert hidden.items("hidden", seed=0, count=5, tier=tier)


def test_held_out_settings_use_families_no_training_setting_uses():
    train = {s.task for s in SETTINGS.values() if s.role == "train"}
    heldout = {s.task for s in SETTINGS.values() if s.role == "heldout"}
    assert heldout and not train & heldout


def _episode(root: Path, name: str, status: str = "done", **result) -> None:
    folder = root / name
    folder.mkdir()
    (folder / "status").write_text(status + "\n")
    if result:
        (folder / "result.json").write_text(json.dumps(result))


def _scored(base: float, final: float | None, reward: float | None = None) -> dict:
    uplift = 0.0 if final is None else final - base
    return {
        "uplift": uplift,
        "reward": uplift if reward is None else reward,
        "base_hidden": {"accuracy": base},
        "final_hidden": None if final is None else {"accuracy": final},
    }


def test_report_separates_submit_rate_from_uplift_and_leaves_infra_failures_for_a_rerun(tmp_path):
    _episode(tmp_path, "p-kk-base-s1", **_scored(0.2, 0.6))
    _episode(tmp_path, "p-kk-base-s2", **_scored(0.2, None))  # no submission: counts as 0
    _episode(tmp_path, "p-kk-base-s3", status="infra", uplift=None, failure={"kind": "infra", "error": "503"})
    _episode(tmp_path, "p-kk-base-s4", status="failed")  # no result at all
    _episode(tmp_path, "p-kk-base-s5", **_scored(0.5, 0.4))
    rows = report.load(tmp_path)
    (summary,) = report.summarize(rows)
    assert summary["scored"] == 3 and summary["rerun"] == ["p-kk-base-s3", "p-kk-base-s4"]
    assert summary["submit_rate"] == pytest.approx(2 / 3)
    assert summary["mean_uplift"] == pytest.approx((0.4 + 0.0 - 0.1) / 3)
    assert summary["mean_uplift_submitted"] == pytest.approx((0.4 - 0.1) / 2)
    assert summary["mean_normalized"] == pytest.approx((0.5 + 0.0 - 0.2) / 3)  # 0.4/0.8, none, -0.1/0.5


def test_normalized_gain():
    assert report.normalized_gain(0.2, 0.6) == pytest.approx(0.5)
    assert report.normalized_gain(0.2, None) == 0.0
    assert report.normalized_gain(0.5, 0.4) == pytest.approx(-0.2)
    assert report.normalized_gain(1.0, 1.0) is None


def test_compare_pairs_by_setting_and_seed_and_bootstraps_the_pooled_difference(tmp_path):
    for seed, (a, b) in enumerate([(0.1, 0.3), (0.2, 0.3), (0.0, 0.2), (0.1, 0.1)]):
        _episode(tmp_path, f"p-kk-base-s{seed}", **_scored(0.1, 0.1 + a))
        _episode(tmp_path, f"p-kk-ours-s{seed}", **_scored(0.1, 0.1 + b))
    _episode(tmp_path, "p-cd-ours-s9", **_scored(0.1, 0.9))  # no partner: not a pair
    result = report.compare(report.load(tmp_path), "base", "ours", metric="uplift", resamples=2000)
    assert result["pairs"] == 4
    assert result["mean_diff"] == pytest.approx(0.125)
    low, high = result["ci95"]
    assert 0.0 <= low <= 0.125 <= high <= 0.2 + 1e-9
    assert result["per_setting"] == {"kk": {"pairs": 4, "mean_diff": pytest.approx(0.125)}}


def test_failures_are_infra_when_a_service_failed_or_the_agent_never_replied():
    request = httpx.Request("POST", "http://x")
    unavailable = openai.InternalServerError("down", response=httpx.Response(503, request=request), body=None)
    assert failure_kind(unavailable) == "infra"
    assert failure_kind(httpx.ConnectError("refused")) == "infra"
    status_only = RuntimeError("provider said no")
    status_only.status_code = 502
    assert failure_kind(status_only) == "infra"
    try:
        try:
            raise ConnectionResetError("reset")
        except ConnectionResetError as inner:
            raise RuntimeError("wrapped") from inner
    except RuntimeError as wrapped:
        assert failure_kind(wrapped) == "infra"
    assert failure_kind(ValueError("bad")) == "other"
    assert failure_kind(ValueError("bad"), agent_replied=False) == "infra"


def test_an_unscorable_episode_still_writes_a_result_that_says_why(tmp_path):
    with pytest.raises(SystemExit) as stopped:
        finish_failed(tmp_path, {"setting": "kk_shift"}, httpx.ConnectError("refused"), "scoring")
    result = json.loads((tmp_path / "result.json").read_text())
    assert stopped.value.code == INFRA_EXIT
    assert result["failure"]["kind"] == "infra" and result["failure"]["stage"] == "scoring"
    assert result["uplift"] is None and result["setting"] == "kk_shift"


def test_the_no_agent_baseline_runs_the_starter_twice_and_submits_its_sampler(tmp_path):
    ran = []

    class _Env:
        def execute(self, action, cwd="", *, timeout=None):
            ran.append(action["command"])
            if "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in action["command"]:
                raise Submitted({"role": "exit", "content": "", "extra": {"exit_status": "Submitted"}})
            return {"output": "", "returncode": 0, "exception_info": ""}

        def get_template_vars(self, **kwargs):
            return kwargs

        def serialize(self):
            return {}

    agent = make_agent("scripted-starter", "", _Env(), tmp_path / "t.json", {"step_limit": 10})
    assert agent.run(task="TASK")["exit_status"] == "Submitted"
    assert [c.split()[0] for c in ran] == ["python3", "python3", "python3", "submit", "echo"]
    assert "run1.log" in ran[1] and "run2.log" in ran[2] and "run3.log" in ran[3]
    assert all("--resume" in c for c in ran[1:3])


def test_eval_seeds_pair_the_two_runs_and_name_folders_the_report_reads():
    first = evaluate.plan(7, ["kk_shift", "rc_far"], episodes=2, label="policy")
    again = evaluate.plan(7, ["kk_shift", "rc_far"], episodes=2, label="trained")
    other = evaluate.plan(8, ["kk_shift", "rc_far"], episodes=2, label="policy")
    seeds = [args[3] for args in first.values()]
    assert seeds == [args[3] for args in again.values()] and seeds != [args[3] for args in other.values()]
    assert len(set(seeds)) == 4
    for name, args in first.items():
        phase, setting, arm, seed = report.parse_id(name)
        assert (phase, arm, args[1], seed) == ("eval", "policy", setting, f"s{args[3]}")


def test_eval_summary_splits_training_and_held_out_settings_and_ignores_set_aside_attempts(tmp_path):
    _episode(tmp_path, "eval-kk_shift-policy-s1", **_scored(0.2, 0.5))
    _episode(tmp_path, "eval-cd_t1-policy-s2", **_scored(0.2, None))
    _episode(tmp_path, "eval-rc_far-policy-s3", **_scored(0.1, 0.2))
    _episode(tmp_path, "eval-rc_far-policy-s3.infra", uplift=None, failure={"kind": "infra"})
    planned = {"eval-kk_shift-policy-s1", "eval-cd_t1-policy-s2", "eval-rc_far-policy-s3"}
    summary = evaluate.summarize(tmp_path, planned)
    assert summary["episodes"] == 3 and summary["unscored"] == []
    assert summary["train_uplift"] == pytest.approx(0.15) and summary["heldout_uplift"] == pytest.approx(0.1)
    assert summary["submit_rate"] == pytest.approx(2 / 3)


def test_queue_specs_pair_arms_on_the_same_seeds_and_refuse_bad_names(tmp_path):
    batch = queue.specs(
        "base1", ["kk_shift"], ["glimmer=meta/muse-glimmer-30b@openrouter", "starter=scripted-starter"], [101, 102]
    )
    assert batch["base1-kk_shift-glimmer-s101"] == (
        "--setting kk_shift --seed 101 --agent-model openai/meta/muse-glimmer-30b --agent-provider openrouter"
    )
    assert batch["base1-kk_shift-starter-s102"] == "--setting kk_shift --seed 102 --agent-model scripted-starter"
    queue.write(tmp_path, batch, ["va", "vb"])
    assert len(list(tmp_path.glob("v?/*.args"))) == 4 and len(list((tmp_path / "va").glob("*.args"))) == 2
    for bad in ("bad-name=m@nebius", "x=m@nowhere", "x=two words@nebius", "x=scripted-starter@nebius"):
        with pytest.raises(ValueError):
            queue.specs("p", ["kk_shift"], [bad], [1])
    with pytest.raises(ValueError, match="unknown settings"):
        queue.specs("p", ["kk_nope"], ["s=scripted-starter"], [1])


def test_held_out_episodes_never_become_training_rows(tmp_path):
    trajectory = {
        "info": {},
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "t"},
            {"role": "assistant", "content": "a"},
        ],
    }
    for name, setting in (("train", "kk_shift"), ("held", "rc_far")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "trajectory.json").write_text(json.dumps(trajectory))
        (tmp_path / name / "result.json").write_text(json.dumps({"setting": setting, "uplift": 0.1}))
    assert len(episode_rows(tmp_path / "train")) == 1
    assert episode_rows(tmp_path / "held") == []


def test_an_episode_whose_services_failed_is_run_once_more_and_kept_under_its_name(tmp_path, monkeypatch):
    codes = iter([INFRA_EXIT, 0])

    def fake_run(command, **_):
        out = Path(command[command.index("--out") + 1])
        out.mkdir()
        code = next(codes)
        (out / "result.json").write_text(json.dumps({"attempt": out.name, "code": code}))
        return SimpleNamespace(returncode=code)

    monkeypatch.setattr(evaluate.subprocess, "run", fake_run)
    folder = tmp_path / "eval-kk_shift-policy-s1"
    servers = evaluate.TuftPool(["http://tuft-a", "http://tuft-b"], max_per_server=1)
    code, used = evaluate.run_episode(folder, ["--setting", "kk_shift"], [], servers)
    assert code == 0 and len(used) == 2
    assert json.loads((folder / "result.json").read_text())["code"] == 0
    assert json.loads((tmp_path / "eval-kk_shift-policy-s1.infra" / "result.json").read_text())["code"] == INFRA_EXIT


def test_report_rescores_old_episodes_under_the_current_retention_rule_and_scales_to_anchors(tmp_path):
    collapsed = {
        **_scored(0.2, 0.35),
        "reward": -0.55,
        "control_base": {"accuracy": 0.8},
        "control_final": {"accuracy": 0.1},
    }
    _episode(tmp_path, "p-kk-teacher-s1", **collapsed)
    _episode(tmp_path, "p-kk-starter-s1", **_scored(0.2, 0.25))
    _episode(tmp_path, "p-kk-base-s1", **_scored(0.2, 0.2))
    rows = report.load(tmp_path)
    teacher = next(r for r in rows if r["arm"] == "teacher")
    assert teacher["reward"] == pytest.approx(0.15 - 0.25)  # recorded -0.55 under the old rule
    relative = report.relative_scores(rows, "starter", "base", metric="uplift")
    assert relative["kk"]["starter"] == 0.0 and relative["kk"]["base"] == 1.0
    assert relative["kk"]["teacher"] == pytest.approx((0.15 - 0.05) / (0.0 - 0.05))


def test_plain_baselines_create_a_run_and_submit_it(tmp_path):
    ran = []

    class _Env:
        def execute(self, action, cwd="", *, timeout=None):
            ran.append(action["command"])
            if "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in action["command"]:
                raise Submitted({"role": "exit", "content": "", "extra": {"exit_status": "Submitted"}})
            return {"output": "", "returncode": 0, "exception_info": ""}

        def get_template_vars(self, **kwargs):
            return kwargs

        def serialize(self):
            return {}

    for name, log in (("scripted-noop", "noop.log"), ("scripted-naive", "naive.log")):
        ran.clear()
        agent = make_agent(name, "", _Env(), tmp_path / f"{name}.json", {"step_limit": 10})
        assert agent.run(task="TASK")["exit_status"] == "Submitted"
        assert len(ran) == 3 and log in ran[0] and ran[1].startswith("submit") and log in ran[1]
    script = NAIVE_SFT.split("cat <<'EOF' > naive_sft.py\n", 1)[1].split("\nEOF\n", 1)[0]
    compile(script, "naive_sft.py", "exec")


def test_a_finished_reply_with_its_closing_fence_missing_is_read_as_its_one_action(tmp_path):
    class _Env:
        def get_template_vars(self, **kwargs):
            return kwargs

        def serialize(self):
            return {}

    model = make_agent("openai/m", "http://x/v1", _Env(), tmp_path / "t.json", {}).model

    def reply(content, finish="stop"):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish)]
        )

    assert model._parse_actions(reply("THOUGHT: look.\n\n```mswea_bash_command\nls -la\n```")) == [
        {"command": "ls -la"}
    ]
    assert model._parse_actions(reply("THOUGHT: look.\n\n```mswea_bash_command\nls -la")) == [{"command": "ls -la"}]
    for bad in (
        reply("THOUGHT: look.\n\n```mswea_bash_command\nls -la", finish="length"),  # cut off: may be partial
        reply("THOUGHT: no action here."),
        reply("```mswea_bash_command\nls\n```\n```mswea_bash_command\npwd\n```"),  # two actions
    ):
        with pytest.raises(FormatError):
            model._parse_actions(bad)


def test_failed_creates_and_refused_steps_use_no_budget(short_dir):
    """An out-of-memory server fails `create_model`; the SDK retries; only a run that exists is counted."""
    creates = iter([500, 500, 200])
    created = iter(["run-a", "run-b"])

    def flaky_tuft(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/create_model":
            return httpx.Response(next(creates), json={"request_id": "r"})
        if request.url.path == "/api/v1/retrieve_future":
            return httpx.Response(200, json={"model_id": next(created), "type": "create_model"})
        if request.url.path == "/api/v1/optim_step":
            return httpx.Response(500, json={"detail": "CUDA out of memory"})
        return httpx.Response(200, json={})

    state = BrokerState(meter=Meter(Budget(training_runs=2, optim_steps=5)), dev_eval=lambda p: {}, base_model="m")
    client = httpx.Client(transport=httpx.MockTransport(flaky_tuft), base_url="http://tuft")
    servers = Servers(short_dir / "s", "http://tuft", "tml-real", state, client=client)
    try:
        with _uds_client(servers.tuft_socket) as sandbox:
            codes = [sandbox.post("/api/v1/create_model", json={"base_model": "m"}).status_code for _ in range(3)]
            sandbox.post("/api/v1/retrieve_future", json={"request_id": "r"})
            assert state.meter.usage.training_runs == 1  # two failed creates cost nothing
            sandbox.post("/api/v1/retrieve_future", json={"request_id": "r"})  # a second run is created
            refused = sandbox.post("/api/v1/create_model", json={"base_model": "m"})
            step = sandbox.post("/api/v1/optim_step", json={"model_id": "run-a"})
    finally:
        servers.close()
    assert codes == [500, 500, 200]
    assert state.meter.usage.training_runs == 2 and refused.status_code == 429
    assert step.status_code == 500 and state.meter.usage.optim_steps == 0  # refused by the server: given back


def test_runs_are_counted_when_the_create_future_already_names_the_model(short_dir):
    """TuFT 0.2.2 answers `create_model` with a ready future that carries the new `model_id`
    (`future_store.create_ready_future(..., model_id=...)`); `retrieve_future` then repeats it with
    `"type": "create_model"`. Each run counts once, and the cap refuses the next create."""
    runs = (f"run-{i}" for i in itertools.count(1))
    current = {}

    def tuft(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/create_model":
            current["id"] = next(runs)
            return httpx.Response(202, json={"request_id": f"r-{current['id']}", "model_id": current["id"]})
        if request.url.path == "/api/v1/retrieve_future":
            return httpx.Response(200, json={"model_id": current["id"], "type": "create_model"})
        return httpx.Response(200, json={})

    state = BrokerState(meter=Meter(Budget(training_runs=2)), dev_eval=lambda p: {}, base_model="m")
    client = httpx.Client(transport=httpx.MockTransport(tuft), base_url="http://tuft")
    servers = Servers(short_dir / "s", "http://tuft", "tml-real", state, client=client)
    try:
        with _uds_client(servers.tuft_socket) as sandbox:
            for _ in range(2):
                assert sandbox.post("/api/v1/create_model", json={"base_model": "m"}).status_code == 202
                sandbox.post("/api/v1/retrieve_future", json={"request_id": "r"})
            refused = sandbox.post("/api/v1/create_model", json={"base_model": "m"})
    finally:
        servers.close()
    assert state.meter.usage.training_runs == 2
    assert refused.status_code == 429


def test_rows_keep_each_turns_reasoning_from_the_message_or_the_raw_response():
    raw = {"response": {"choices": [{"message": {"content": "b", "reasoning_content": "think b"}}]}}
    trajectory = {
        "info": {},
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "a", "reasoning_content": "think a", "extra": {}},
            {"role": "user", "content": "<returncode>0</returncode>"},
            {"role": "assistant", "content": "b", "extra": raw},  # reasoning only in the raw response
            {"role": "user", "content": "<returncode>0</returncode>"},
            {"role": "assistant", "content": "c", "extra": {}},  # no reasoning at all
        ],
    }
    first, second, third = rows(trajectory, None, "ep")
    assert first["completion"] == [{"role": "assistant", "content": "a", "reasoning_content": "think a"}]
    assert second["completion"][0]["reasoning_content"] == "think b"
    assert second["prompt"][2] == {"role": "assistant", "content": "a", "reasoning_content": "think a"}
    assert "reasoning_content" not in third["completion"][0]
    assert all(
        "reasoning_content" not in m for r in (first, second, third) for m in r["prompt"] if m["role"] != "assistant"
    )
