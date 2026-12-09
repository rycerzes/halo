import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from posttrain_broker.episode import evaluate
from posttrain_broker.episode.run import INFRA_EXIT


class Servers:
    """A fake `subprocess.run` for episodes: records how many episodes each TuFT server holds at once."""

    def __init__(self, codes=None):
        self.lock = threading.Lock()
        self.now: dict[str, int] = {}
        self.most: dict[str, int] = {}
        self.commands: list[list[str]] = []
        self.codes = iter(codes) if codes is not None else None

    def run(self, command, **_):
        url = command[command.index("--tuft-url") + 1]
        with self.lock:
            self.commands.append(command)
            self.now[url] = self.now.get(url, 0) + 1
            self.most[url] = max(self.most.get(url, 0), self.now[url])
            code = next(self.codes) if self.codes is not None else 0
        time.sleep(random.uniform(0.001, 0.02))
        out = Path(command[command.index("--out") + 1])
        out.mkdir(parents=True)
        (out / "result.json").write_text(json.dumps({"code": code}))
        with self.lock:
            self.now[url] -= 1
        return SimpleNamespace(returncode=code)


def run_all(tmp_path, servers: evaluate.TuftPool, concurrency: int, episodes: int) -> list[tuple[int, list[str]]]:
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        return list(
            pool.map(
                lambda i: evaluate.run_episode(tmp_path / f"eval-kk_shift-policy-s{i}", [], [], servers),
                range(episodes),
            )
        )


def test_no_server_ever_holds_two_episodes_when_there_are_as_many_servers_as_episodes_at_once(tmp_path, monkeypatch):
    fake = Servers()
    monkeypatch.setattr(evaluate.subprocess, "run", fake.run)
    urls = ["http://tuft-a", "http://tuft-b", "http://tuft-c"]
    runs = run_all(tmp_path, evaluate.TuftPool(urls, max_per_server=4), concurrency=3, episodes=30)
    assert max(fake.most.values()) == 1
    assert set(fake.most) == set(urls)
    assert all(code == 0 and len(used) == 1 for code, used in runs)


def test_a_server_holds_at_most_max_per_server_episodes(tmp_path, monkeypatch):
    fake = Servers()
    monkeypatch.setattr(evaluate.subprocess, "run", fake.run)
    run_all(
        tmp_path, evaluate.TuftPool(["http://tuft-a", "http://tuft-b"], max_per_server=2), concurrency=4, episodes=40
    )
    assert max(fake.most.values()) <= 2


def test_one_server_runs_every_episode_as_before(tmp_path, monkeypatch):
    fake = Servers()
    monkeypatch.setattr(evaluate.subprocess, "run", fake.run)
    runs = run_all(
        tmp_path, evaluate.TuftPool(["http://localhost:10610"], max_per_server=4), concurrency=4, episodes=8
    )
    assert {url for _, used in runs for url in used} == {"http://localhost:10610"}
    assert all(command.count("--tuft-url") == 1 for command in fake.commands)


def test_a_rerun_leases_a_server_again(tmp_path, monkeypatch):
    fake = Servers(codes=[INFRA_EXIT, 0])
    monkeypatch.setattr(evaluate.subprocess, "run", fake.run)
    servers = evaluate.TuftPool(["http://tuft-a", "http://tuft-b"], max_per_server=1)
    with servers.lease() as busy:  # another episode holds this one for the whole test
        code, used = evaluate.run_episode(tmp_path / "eval-kk_shift-policy-s1", [], [], servers)
    assert code == 0 and len(used) == 2 and busy not in used
    assert servers.held == {"http://tuft-a": 0, "http://tuft-b": 0}


@pytest.mark.parametrize(
    "urls",
    [
        ["--tuft-url", "http://a", "http://b"],
        ["--tuft-url", "http://a", "--tuft-url", "http://b"],
    ],
)
def test_tuft_urls_may_be_listed_or_repeated(urls, tmp_path, monkeypatch):
    seen = {}

    class _Stop(Exception):
        pass

    def stop(checks):
        seen["tuft"] = [check.name for check in checks if check.step == "tuft"]
        raise _Stop

    monkeypatch.setattr(sys, "argv", ["evaluate", "--seed", "0", "--out", str(tmp_path), "--concurrency", "8", *urls])
    monkeypatch.setattr(evaluate.preflight, "run", stop)
    with pytest.raises(_Stop):
        evaluate.main()
    assert seen["tuft"] == ["TuFT 0", "TuFT 1"]


def test_the_same_server_twice_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys, "argv", ["evaluate", "--seed", "0", "--out", str(tmp_path), "--tuft-url", "http://a", "http://a"]
    )
    with pytest.raises(SystemExit):
        evaluate.main()


def test_a_server_that_refuses_adapters_is_quarantined_and_the_episode_rerun_elsewhere(tmp_path, monkeypatch):
    """Dec 7: once vLLM on one TuFT server refused an adapter ('... is unsupported LoRA weight'), every later adapter
    load on that server failed too (4 episodes on one server, 0 on the other). The pool stops leasing it after the
    first such failure, and the rerun goes to another server."""
    bad = "http://tuft-a"
    seen = []

    def run(command, **_):
        url = command[command.index("--tuft-url") + 1]
        out = Path(command[command.index("--out") + 1])
        out.mkdir(parents=True)
        seen.append(url)
        if url == bad:
            error = "Call to add_lora method failed: 'model.layers.0.mlp.down_proj.lora_A.x.weight is unsupported LoRA weight'"
            (out / "result.json").write_text(json.dumps({"failure": {"kind": "infra", "error": error}}))
            return SimpleNamespace(returncode=INFRA_EXIT)
        (out / "result.json").write_text(json.dumps({"failure": None}))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(evaluate.subprocess, "run", run)
    servers = evaluate.TuftPool([bad, "http://tuft-b"], max_per_server=1)
    results = [evaluate.run_episode(tmp_path / f"eval-kk_shift-policy-s{i}", [], [], servers) for i in range(4)]
    assert results[0] == (0, [bad, "http://tuft-b"])
    assert all(used == ["http://tuft-b"] for _, used in results[1:])
    assert servers.quarantined == [bad]


def test_leasing_fails_loudly_when_every_server_is_quarantined():
    servers = evaluate.TuftPool(["http://tuft-a"], max_per_server=1)
    servers.quarantine("http://tuft-a")
    with pytest.raises(RuntimeError, match="every TuFT server"), servers.lease():
        pass


def test_a_poisoned_only_server_fails_its_episodes_without_crashing_the_eval(tmp_path, monkeypatch):
    """One TuFT server (the 2-GPU layout): after it refuses an adapter, the rerun and every later episode can't lease
    a server. Each is an infra failure, not an exception, so evaluate.py still writes its RESULT line."""
    runs = []

    def run(command, **_):
        out = Path(command[command.index("--out") + 1])
        out.mkdir(parents=True)
        runs.append(out.name)
        error = "Worker failed with error 'model.layers.0.mlp.down_proj.lora_A.x.weight is unsupported LoRA weight'"
        (out / "result.json").write_text(json.dumps({"failure": {"kind": "infra", "error": error}}))
        return SimpleNamespace(returncode=INFRA_EXIT)

    monkeypatch.setattr(evaluate.subprocess, "run", run)
    servers = evaluate.TuftPool(["http://tuft-a"], max_per_server=4)
    first = evaluate.run_episode(tmp_path / "eval-kk_shift-policy-s1", [], [], servers)
    later = evaluate.run_episode(tmp_path / "eval-kk_shift-policy-s2", [], [], servers)
    assert first == (INFRA_EXIT, ["http://tuft-a"]) and later == (INFRA_EXIT, [])
    assert runs == ["eval-kk_shift-policy-s1"]
    assert "every TuFT server is quarantined" in (tmp_path / "eval-kk_shift-policy-s2.log").read_text()


class _Stop(Exception):
    pass


def evaluate_until_preflight(tmp_path, monkeypatch, *argv):
    """Run evaluate.main up to its main preflight; return what it would check and the Modal pool it asked for."""
    seen = {"pools": [], "checks": [], "order": []}

    class FakePool:
        def __init__(self, count, key, **kwargs):
            seen["pools"].append({"count": count, "key": key, **kwargs})
            self.closed = False

        def start(self):
            seen["order"].append("pool")
            return [f"https://tuft-{i}.modal.run" for i in range(seen["pools"][-1]["count"])]

        def close(self):
            seen["closed"] = True

        def record(self):
            return {}

    def run(checks):
        names = [check.step for check in checks]
        if names == ["modal"]:
            return
        seen["checks"] += [name for name in names if name != "tuft"]
        seen["order"] += [name for name in names if name != "tuft"]
        if "tuft" not in names:  # the cheap checks, before any TuFT server is asked for
            return
        seen["order"].append("tuft")
        seen["tuft"] = [check.name for check in checks if check.step == "tuft"]
        raise _Stop

    monkeypatch.setenv("TUFT_API_KEY", "")  # recorded, so evaluate's own setting is undone after the test
    monkeypatch.delenv("TUFT_API_KEY")
    monkeypatch.setattr(evaluate.remote_tuft, "RemoteTuftPool", FakePool)
    monkeypatch.setattr(evaluate.preflight, "run", run)
    monkeypatch.setattr(sys, "argv", ["evaluate", "--seed", "0", "--out", str(tmp_path), *argv])
    with pytest.raises(_Stop):
        evaluate.main()
    return seen


def test_without_a_url_tuft_starts_on_modal_with_enough_servers_and_the_sweep_config(tmp_path, monkeypatch):
    seen = evaluate_until_preflight(tmp_path, monkeypatch, "--concurrency", "14", "--max-per-tuft", "4")
    (pool,) = seen["pools"]
    assert pool["count"] == 4 and pool["gpu"] == "B200"
    assert (pool["micro_batch"], pool["max_loras"], pool["sampling_fraction"]) == (8, 16, 0.2)
    assert pool["key"].startswith("tml-") and os.environ["TUFT_API_KEY"] == pool["key"]
    assert seen["tuft"] == ["TuFT 0", "TuFT 1", "TuFT 2", "TuFT 3"]
    assert "gpus" not in seen["checks"] and seen["closed"]
    assert seen["order"].index("pool") > seen["order"].index("hub")  # GPU servers only after the cheap checks pass
    assert seen["order"][-1] == "tuft"


def test_a_given_url_keeps_tuft_on_the_node(tmp_path, monkeypatch):
    seen = evaluate_until_preflight(tmp_path, monkeypatch, "--tuft-url", "http://a")
    assert seen["pools"] == [] and seen["tuft"] == ["TuFT 0"] and "gpus" in seen["checks"]


def test_node_mode_without_a_url_is_todays_local_server(tmp_path, monkeypatch):
    seen = evaluate_until_preflight(tmp_path, monkeypatch, "--tuft-on", "node")
    assert seen["pools"] == [] and seen["tuft"] == ["TuFT 0"]


def test_a_modal_sandbox_with_node_tuft_checks_modal_credentials(tmp_path, monkeypatch):
    seen = evaluate_until_preflight(tmp_path, monkeypatch, "--tuft-url", "http://a", "--sandbox", "modal")
    assert seen["checks"][0] == "modal" and "sandbox" in seen["checks"]  # the Modal sandbox's own checks


def test_no_modal_server_is_a_preflight_failure(tmp_path, monkeypatch, capsys):
    class NoServer:
        def __init__(self, *args, **kwargs):
            self.closed = False

        def start(self):
            raise RuntimeError("no TuFT server on Modal came up")

        def close(self):
            self.closed = True

    monkeypatch.setattr(evaluate.remote_tuft, "RemoteTuftPool", NoServer)
    monkeypatch.setattr(evaluate.preflight, "run", lambda checks: None)
    monkeypatch.setattr(sys, "argv", ["evaluate", "--seed", "0", "--out", str(tmp_path)])
    with pytest.raises(SystemExit) as stop:
        evaluate.main()
    assert stop.value.code == evaluate.PREFLIGHT_EXIT
    result = capsys.readouterr().out.strip().splitlines()[-1]
    assert result.startswith("RESULT ") and "no TuFT server on Modal came up" in result
