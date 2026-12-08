import json
from types import SimpleNamespace

from posttrain_broker.episode import branch
from posttrain_broker.episode.branch import Brancher, action_of
from posttrain_broker.episode.broker import BrokerState, Budget, Meter

REPLY = "THOUGHT\n\n```mswea_bash_command\necho hi > made.txt\n```"


def test_action_of_reads_like_the_harness():
    assert action_of(REPLY, "stop") == "echo hi > made.txt"
    assert action_of("x\n\n```mswea_bash_command\nls -la", "stop") == "ls -la"
    assert action_of("x\n\n```mswea_bash_command\nls -la", "length") is None
    assert action_of(REPLY + "\n\n```mswea_bash_command\nls\n```", "stop") is None


class FakeEnvironment:
    def __init__(self, session):
        self.session = session
        self.commands = []

    def execute(self, action):
        self.commands.append(action["command"])
        (self.session.workspace / "made.txt").write_text("branch")
        self.session.state.meter.charge("training_runs")
        self.session.state.owned.add("run-from-branch")
        return {"returncode": 0, "output": "ok", "exception_info": ""}


def test_branch_runs_each_teacher_and_restores_the_episode(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "notes.md").write_text("agent's file")
    state = BrokerState(meter=Meter(Budget()), dev_eval=lambda path: {}, base_model="m")
    state.owned.add("agent-run")
    session = SimpleNamespace(root=tmp_path, workspace=workspace, state=state, started=100.0)
    session.environment = FakeEnvironment(session)
    asked = []

    def fake_ask(model, provider, extra, messages, api_key=None):
        asked.append((model, provider, api_key, [m.keys() for m in messages]))
        return {"content": REPLY, "finish_reason": "stop", "reasoning_chars": 0, "seconds": 0.1}

    monkeypatch.setattr(branch, "ask", fake_ask)
    brancher = Brancher(session, ["k=kimi@nebius", 'u=ultra@baseten{"top_k":-1}'], {"nebius": "K"}, 0, tmp_path)
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "t", "extra": {"x": 1}}]
    spent = brancher.run(messages, turn=3)

    assert brancher.done and spent >= 0 and session.started >= 100.0
    assert session.environment.commands == ["echo hi > made.txt"] * 2
    assert not (workspace / "made.txt").exists() and (workspace / "notes.md").read_text() == "agent's file"
    assert state.meter.usage.training_runs == 0
    assert state.owned.owns_id("agent-run") and not state.owned.owns_id("run-from-branch")
    assert not (tmp_path / "branch-backup").exists()
    assert asked[0][2] == "K" and all("extra" not in keys for keys in asked[0][3])
    records = [json.loads(line) for line in (tmp_path / "branches.jsonl").read_text().splitlines()]
    assert [r["teacher"] for r in records] == ["k", "u"]
    assert records[0]["executed"]["returncode"] == 0 and records[0]["executed"]["used"] == {"training_runs": 1}
