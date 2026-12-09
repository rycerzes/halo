import base64
import re
from pathlib import Path

import pytest
import yaml
from posttrain_broker.episode import remote_tuft

PACKAGE = Path(__file__).resolve().parents[1]


class FakeSandbox:
    def __init__(self, exits: bool = False):
        self.terminated = False
        self.exits = exits

    def poll(self):
        return 1 if self.exits else None

    def terminate(self):
        self.terminated = True


def pool(count, *, bad=(), exits=(), unhealthy=(), timeout=0.3, **kwargs):
    made: dict[int, FakeSandbox] = {}

    def create(index):
        if index in bad:
            raise RuntimeError("no B200 capacity")
        made[index] = FakeSandbox(exits=index in exits)
        return made[index], f"https://tuft-{index}.modal.run/"

    def healthy(url):
        return int(re.search(r"tuft-(\d+)", url).group(1)) not in unhealthy

    p = remote_tuft.RemoteTuftPool(
        count,
        "tml-test",
        create=create,
        healthy=healthy,
        timeout=timeout,
        poll_interval=0.01,
        log=lambda _: None,
        **kwargs,
    )
    return p, made


def test_every_server_arrives():
    p, made = pool(3)
    assert p.start() == [f"https://tuft-{i}.modal.run" for i in range(3)]
    record = p.record()
    assert record["asked"] == 3 and record["ready"] == 3 and record["failed"] == []
    assert not any(s.terminated for s in made.values())
    p.close()
    assert all(s.terminated for s in made.values())


def test_the_eval_goes_on_with_the_servers_that_arrive_and_terminates_the_rest():
    p, made = pool(4, bad={1}, unhealthy={2}, exits={3})
    assert p.start() == ["https://tuft-0.modal.run"]
    assert made[2].terminated and made[3].terminated and not made[0].terminated
    failed = " ".join(p.record()["failed"])
    assert "server 1: RuntimeError: no B200 capacity" in failed
    assert "server 2: not healthy" in failed and "server 3: exited" in failed


def test_no_server_stops_the_eval_and_leaves_nothing_running():
    p, made = pool(2, unhealthy={0, 1})
    with pytest.raises(RuntimeError, match="no TuFT server on Modal came up"):
        p.start()
    assert all(s.terminated for s in made.values())


def test_close_terminates_every_server_even_when_the_eval_fails():
    p, made = pool(2)
    with pytest.raises(ZeroDivisionError), p:
        p.start()
        1 / 0  # noqa: B018
    assert all(s.terminated for s in made.values())


def test_one_failed_terminate_does_not_keep_the_others_running():
    p, made = pool(2)
    p.start()

    def boom():
        raise RuntimeError("already gone")

    made[0].terminate = boom
    p.close()
    assert made[1].terminated


def test_default_servers_hold_at_most_the_cap_each():
    assert remote_tuft.default_servers(14, 4) == 4
    assert remote_tuft.default_servers(4, 4) == 1
    assert remote_tuft.default_servers(1, 4) == 1


def test_config_template_matches_the_judges_file():
    """remote_tuft carries tuft_config.yaml's content because the installed package has no deploy/ folder."""
    committed = yaml.safe_load((PACKAGE / "deploy/judge/tuft_config.yaml").read_text())
    assert yaml.safe_load(remote_tuft.CONFIG_TEMPLATE) == committed


def test_config_has_the_sweep_settings_and_no_key():
    config = yaml.safe_load(remote_tuft.render_config())
    model = config["supported_models"][0]
    assert (model["micro_batch_size"], model["max_loras"], model["sampling_memory_fraction"]) == (8, 16, 0.2)
    assert model["model_path"] == "Qwen/Qwen3-0.6B" and list(config["authorized_users"]) == ["@KEY@"]
    committed = yaml.safe_load(remote_tuft.render_config(None, None, None))["supported_models"][0]
    assert "micro_batch_size" not in committed and committed["max_loras"] == 8


def test_the_launch_command_carries_no_key():
    script = remote_tuft.launch_script(remote_tuft.render_config())
    assert "tml-" not in script and "os.environ['TUFT_API_KEY']" in script
    encoded = re.search(r"b64decode\('([^']+)'\)", script).group(1)
    assert "@KEY@" in base64.b64decode(encoded).decode()


def eval_modal(*argv, env=None):
    import os  # noqa: PLC0415
    import subprocess  # noqa: PLC0415

    environ = {k: v for k, v in os.environ.items() if not k.startswith("MODAL_TOKEN")} | (env or {})
    return subprocess.run(
        ["bash", str(PACKAGE / "deploy/judge/eval_modal.sh"), *argv],
        capture_output=True,
        text=True,
        env=environ,
        check=False,
    )


def test_eval_modal_dry_run_prints_the_plan_and_starts_nothing(tmp_path):
    out = eval_modal(
        "--policy-url",
        "http://vllm:8000/v1",
        "--seed",
        "5001",
        "--out",
        str(tmp_path / "e"),
        "--tuft-gpu",
        "L4",
        "--dry-run",
        env={"MODAL_TOKEN_ID": "x", "MODAL_TOKEN_SECRET": "y", "PB_WORK": str(tmp_path / "w")},
    )
    assert out.returncode == 0, out.stderr
    plan = out.stdout
    assert "--tuft-on modal --tuft-gpu L4" in plan and "--sandbox modal" in plan
    assert "--agent-model openai/lightning --agent-api-base http://vllm:8000/v1" in plan
    assert "Modal credentials: set" in plan
    assert not (tmp_path / "w").exists() and not (tmp_path / "e").exists()


def test_eval_modal_needs_a_policy_or_an_agent_and_says_when_modal_keys_are_missing(tmp_path):
    out = eval_modal("--seed", "0", "--out", str(tmp_path / "e"), "--dry-run")
    assert out.returncode == 64 and "--policy-url is required" in out.stderr
    out = eval_modal(
        "--seed", "0", "--out", str(tmp_path / "e"), "--dry-run", "--", "--agent-model", "scripted-starter"
    )
    assert out.returncode == 0 and "Modal credentials: MISSING" in out.stdout
    out = eval_modal("--seed", "0", "--out", str(tmp_path / "e"), "--", "--agent-model", "scripted-starter")
    assert out.returncode == 65 and "MODAL_TOKEN_ID" in out.stderr


def test_the_episode_keeps_modal_credentials_it_took_out_of_its_environment():
    from posttrain_broker.episode import run
    from posttrain_broker.episode.redaction import take_secrets

    env = {"MODAL_TOKEN_ID": "ak-" + "a" * 22, "MODAL_TOKEN_SECRET": "as-" + "b" * 22, "HOME": "/home/x"}
    secrets = take_secrets(env)
    assert "MODAL_TOKEN_ID" not in env and "MODAL_TOKEN_SECRET" not in env  # gone from what anything could inherit
    assert run.modal_credentials(secrets) == ("ak-" + "a" * 22, "as-" + "b" * 22)
    assert run.modal_credentials({}) is None  # then Modal reads its own config
