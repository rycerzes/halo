import subprocess
import sys

import pytest
from minisweagent.exceptions import Submitted
from posttrain_broker.episode import evaluate, run
from posttrain_broker.episode.redaction import (
    REDACTED,
    redact_tree,
    redact_value,
    secret_values,
    take_secrets,
)
from posttrain_broker.episode.run import KeyFromEnvTextModel, harness_version, make_agent
from posttrain_broker.episode.session import BudgetedEnvironment, Infrastructure
from posttrain_broker.episode.workspace import SANDBOX_API_KEY

TUFT = "tuft-real-key-0123456789"
AGENT = "sk-agent-real-key-abcdef"


def test_take_secrets_moves_every_secret_looking_variable_out_of_the_environment():
    environ = {
        "TUFT_API_KEY": TUFT,
        "AGENT_API_KEY": AGENT,
        "TOKEN_NEBIUS_SWAPNIL": "nb-0123456789abcdef",
        "HF_TOKEN": "hf_0123456789abcdef",
        "PATH": "/usr/bin",
        "TINKER_API_KEY": SANDBOX_API_KEY,  # the sandbox placeholder is not a secret
        "SHORT_KEY": "abc",  # too short to blank safely
    }
    taken = take_secrets(environ)
    assert set(taken) == {"TUFT_API_KEY", "AGENT_API_KEY", "TOKEN_NEBIUS_SWAPNIL", "HF_TOKEN"}
    assert set(environ) == {"PATH", "TINKER_API_KEY", "SHORT_KEY"}


def test_redact_value_blanks_secrets_in_nested_command_output():
    values = secret_values([TUFT, AGENT, "short"])
    output = {
        "output": f"TUFT_API_KEY={TUFT}\nAGENT_API_KEY={AGENT}\nPATH=/usr/bin",
        "returncode": 0,
        "extra": {"exception": f"failed with {TUFT}", "list": [AGENT, 3]},
    }
    clean = redact_value(output, values)
    text = str(clean)
    assert TUFT not in text and AGENT not in text
    assert clean["output"].startswith(f"TUFT_API_KEY={REDACTED}") and "PATH=/usr/bin" in clean["output"]
    assert clean["returncode"] == 0 and clean["extra"]["list"][1] == 3


def test_budgeted_environment_blanks_the_tuft_key_and_operator_secrets_from_every_observation():
    class _Env:
        def execute(self, action, cwd="", *, timeout=None):
            return {"output": f"{TUFT} {AGENT} /proc/1/environ", "returncode": 0, "exception_info": f"{AGENT}"}

    env = BudgetedEnvironment(_Env(), lambda: "[left] time 1 min", (TUFT, AGENT))
    out = env.execute({"command": "env"})
    assert TUFT not in str(out) and AGENT not in str(out)
    assert out["output"].endswith("[left] time 1 min")


def test_infrastructure_never_prints_its_keys():
    infra = Infrastructure(tuft_url="http://t", tuft_api_key=TUFT, sandbox_python=sys.executable, secrets=(AGENT,))
    assert TUFT not in repr(infra) and AGENT not in repr(infra)


def test_redact_tree_cleans_files_in_place_and_reports_counts(tmp_path):
    (tmp_path / "ep").mkdir()
    (tmp_path / "ep" / "trajectory.json").write_text(f'{{"content": "TUFT_API_KEY={TUFT}"}}')
    (tmp_path / "ep" / "clean.txt").write_text("nothing here")
    (tmp_path / "worker.log").write_text(f"{AGENT} twice {AGENT}")
    changed, blanked = redact_tree([tmp_path / "ep", tmp_path / "worker.log"], secret_values([TUFT, AGENT]))
    assert (changed, blanked) == (2, 3)
    assert TUFT not in (tmp_path / "ep" / "trajectory.json").read_text()
    assert (tmp_path / "worker.log").read_text() == f"{REDACTED} twice {REDACTED}"


def test_redaction_cli_reads_the_values_from_its_own_environment(tmp_path):
    (tmp_path / "log.txt").write_text(f"leaked {TUFT}")
    done = subprocess.run(
        [sys.executable, "-m", "posttrain_broker.episode.redaction", str(tmp_path)],
        env={"TUFT_API_KEY": TUFT, "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert TUFT not in done.stdout and "files_changed=1 occurrences=1" in done.stdout
    assert (tmp_path / "log.txt").read_text() == f"leaked {REDACTED}"


def test_redaction_cli_fails_on_a_secret_it_cannot_blank_and_names_only_the_file(tmp_path):
    """Workers upload the whole episode folder, binary files included; a secret left in one must stop the upload."""
    (tmp_path / "data.npy").write_bytes(b"\x93NUMPY" + TUFT.encode() + b"\x00")
    (tmp_path / "log.txt").write_text(f"leaked {TUFT}")
    done = subprocess.run(
        [sys.executable, "-m", "posttrain_broker.episode.redaction", str(tmp_path)],
        env={"TUFT_API_KEY": TUFT, "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode != 0
    assert "data.npy" in done.stdout + done.stderr and TUFT not in done.stdout + done.stderr
    assert (tmp_path / "log.txt").read_text() == f"leaked {REDACTED}"


def test_redaction_cli_passes_binary_files_without_secrets(tmp_path):
    (tmp_path / "data.npy").write_bytes(b"\x93NUMPY\x00\x01")
    done = subprocess.run(
        [sys.executable, "-m", "posttrain_broker.episode.redaction", str(tmp_path)],
        env={"TUFT_API_KEY": TUFT, "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0


def test_the_agent_key_lives_on_the_model_class_not_in_the_environment_or_trajectory(tmp_path, monkeypatch):
    monkeypatch.setattr(KeyFromEnvTextModel, "api_key", AGENT)
    seen = {}

    def fake_query(self, messages, **kwargs):
        seen.update(kwargs)
        raise RuntimeError("stop")

    monkeypatch.setattr(run.LitellmTextbasedModel, "_query", fake_query)

    class _Env:
        def execute(self, action, cwd="", *, timeout=None):
            return {"output": "", "returncode": 0, "exception_info": ""}

        def get_template_vars(self, **kwargs):
            return kwargs

        def serialize(self):
            return {}

    agent = make_agent("openai/some-model", "http://localhost:1/v1", _Env(), tmp_path / "t.json", {"step_limit": 1})
    with pytest.raises(RuntimeError):
        agent.model._query([{"role": "user", "content": "hi"}])
    assert seen["api_key"] == AGENT
    agent.save(tmp_path / "t.json")
    assert AGENT not in (tmp_path / "t.json").read_text()


def test_harness_version_hashes_the_installed_sources():
    first, again = harness_version(), harness_version()
    assert first == again and len(first["source_sha256"]) == 16 and "build" in first


@pytest.mark.parametrize(
    ("argv", "ok"),
    [
        (["--concurrency", "4", "--tuft-on", "node"], True),
        (["--concurrency", "5", "--tuft-on", "node"], False),
        (["--concurrency", "8", "--tuft-url", "http://a", "--tuft-url", "http://b"], True),
        (["--concurrency", "9", "--tuft-url", "http://a", "--tuft-url", "http://b"], False),
        (["--concurrency", "8", "--max-per-tuft", "8", "--tuft-on", "node"], True),
        (["--concurrency", "9", "--tuft-servers", "2"], False),
    ],
)
def test_evaluate_refuses_more_than_four_episodes_per_tuft_server(argv, ok, tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["evaluate", "--seed", "0", "--out", str(tmp_path), *argv])

    class _Stop(Exception):
        pass

    def stop(*_args, **_kwargs):
        raise _Stop

    monkeypatch.setattr(evaluate.preflight, "run", stop)
    with pytest.raises(_Stop if ok else SystemExit):
        evaluate.main()


def test_submitted_is_not_swallowed_by_redaction():
    class _Env:
        def execute(self, action, cwd="", *, timeout=None):
            raise Submitted({"role": "exit", "content": "done", "extra": {"exit_status": "Submitted"}})

    with pytest.raises(Submitted):
        BudgetedEnvironment(_Env(), lambda: "", (TUFT,)).execute({"command": "x"})
