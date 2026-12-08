import json
from types import SimpleNamespace

from minisweagent.exceptions import Submitted
from posttrain_broker.episode import branch, run
from posttrain_broker.episode.branch import Brancher, action_of
from posttrain_broker.episode.broker import BrokerState, Budget, Meter

REPLY = "THOUGHT\n\n```mswea_bash_command\necho hi > made.txt\n```"


def test_action_of_reads_like_the_harness():
    assert action_of(REPLY, "stop") == "echo hi > made.txt"
    assert action_of("x\n\n```mswea_bash_command\nls -la", "stop") == "ls -la"
    assert action_of("x\n\n```mswea_bash_command\nls -la", "length") is None
    assert action_of(REPLY + "\n\n```mswea_bash_command\nls\n```", "stop") is None


class FakeEnvironment:
    """Each command writes a file, creates a TuFT run and spends `kind` from the meter."""

    def __init__(self, session, kind="training_runs"):
        self.session = session
        self.kind = kind
        self.commands = []

    def execute(self, action):
        self.commands.append(action["command"])
        n = len(self.commands)
        (self.session.workspace / f"made{n}.txt").write_text("branch")
        self.session.state.meter.charge(self.kind)
        self.session.state.owned.add(f"run-from-branch-{n}")
        return {"returncode": 0, "output": "ok", "exception_info": ""}


def make_session(tmp_path, kind="training_runs"):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "notes.md").write_text("agent's file")
    state = BrokerState(meter=Meter(Budget()), dev_eval=lambda path: {}, base_model="m")
    state.owned.add("agent-run")
    session = SimpleNamespace(root=tmp_path, workspace=workspace, state=state, started=100.0)
    session.environment = FakeEnvironment(session, kind)
    return session


def fake_ask(asked):
    def ask(model, provider, extra, messages, api_key=None):
        asked.append((model, api_key, messages))
        return {"content": REPLY, "finish_reason": "stop", "reasoning": "think", "reasoning_chars": 5, "seconds": 0.1}

    return ask


def observe(output, offset):
    return [{"role": "user", "content": f"<returncode>{output['returncode']}</returncode> step {offset}"}]


def records(tmp_path):
    return [json.loads(line) for line in (tmp_path / "branches.jsonl").read_text().splitlines()]


def test_branch_rolls_each_teacher_forward_and_restores_the_episode(tmp_path, monkeypatch):
    session = make_session(tmp_path)
    asked = []
    monkeypatch.setattr(branch, "ask", fake_ask(asked))
    brancher = Brancher(session, ["k=kimi@nebius", 'u=ultra@baseten{"top_k":-1}'], {"nebius": "K"}, 0, tmp_path)
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "t", "extra": {"x": 1}}]
    spent = brancher.branch("failure", 3, messages, observe)

    assert spent >= 0 and session.started >= 100.0 and brancher.points == 1
    assert len(session.environment.commands) == 6  # 3 steps per teacher
    assert sorted(p.name for p in session.workspace.iterdir()) == ["notes.md"]
    assert session.state.meter.usage.training_runs == 0
    assert session.state.owned.owns_id("agent-run") and not session.state.owned.owns_id("run-from-branch-1")
    assert not list(tmp_path.glob("branch-snapshot-*"))
    model, key, prompt = asked[1]  # the kimi branch's second step sees its first action and its observation
    assert model == "kimi" and key == "K" and all("extra" not in m for m in prompt)
    assert prompt[-2] == {"role": "assistant", "content": REPLY, "reasoning_content": "think"}
    assert prompt[-1]["content"].endswith("step 1")
    got = records(tmp_path)
    assert [(r["point"], r["teacher"], len(r["steps"])) for r in got] == [("failure", "k", 3), ("failure", "u", 3)]
    assert got[0]["steps"][0]["executed"]["used"] == {"training_runs": 1}
    assert got[0]["runs"]["created"] == 3


def test_roll_stops_at_a_milestone(tmp_path, monkeypatch):
    session = make_session(tmp_path, kind="optim_steps")
    monkeypatch.setattr(branch, "ask", fake_ask([]))
    brancher = Brancher(session, ["u=ultra@baseten"], {}, 0, tmp_path)
    brancher.branch("failure", 1, [{"role": "system", "content": "s"}], observe)
    assert len(records(tmp_path)[0]["steps"]) == 1


def test_branch_from_an_earlier_state_returns_to_the_present(tmp_path, monkeypatch):
    session = make_session(tmp_path)
    monkeypatch.setattr(branch, "ask", fake_ask([]))
    brancher = Brancher(session, ["u=ultra@baseten"], {}, 0, tmp_path, roll_steps=1)
    before = brancher.snapshot()
    (session.workspace / "later.txt").write_text("the agent's failed step")  # the episode moves on
    session.state.meter.charge("dev_evals")
    seen = []
    session.environment.execute = lambda action: (
        seen.append(sorted(p.name for p in session.workspace.iterdir())) or {"returncode": 0, "output": "ok"}
    )
    brancher.branch("before_failure", 2, [{"role": "system", "content": "s"}], observe, at=before)
    assert seen == [["notes.md"]]  # the teacher acted in the earlier state
    assert sorted(p.name for p in session.workspace.iterdir()) == ["later.txt", "notes.md"]
    assert session.state.meter.usage.dev_evals == 1
    Brancher.discard(before)


class _Env:
    """Commands named fail* return code 1; the submit marker ends the episode."""

    def execute(self, action, cwd="", *, timeout=None):
        command = action["command"]
        if "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in command:
            raise Submitted({"role": "exit", "content": "", "extra": {"exit_status": "Submitted"}})
        return {"output": command, "returncode": 1 if command.startswith("fail") else 0, "exception_info": ""}

    def get_template_vars(self, **kwargs):
        return kwargs

    def serialize(self):
        return {}


class _Recorder(Brancher):
    """Records where the agent branches; no teachers, no workspace."""

    def __init__(self, late_after=None):
        self.points, self.failures, self.late_done, self.calls = 0, 0, False, []
        self.last_failure_turn = None
        self.late_after = late_after
        self.steps = 0

    def snapshot(self):
        return "snap"

    @staticmethod
    def discard(snap):
        pass

    def branch(self, kind, turn, messages, observe, at=None):
        self.points += 1
        self.calls.append((kind, turn, messages[-1]["role"], at))
        return 0.0

    def late_point(self):
        self.steps += 1
        return not self.late_done and self.late_after is not None and self.steps >= self.late_after


def test_agent_branches_before_and_at_the_first_failures_only(tmp_path, monkeypatch):
    commands = ("ls", "fail-a", "fail-b", "ls", "fail-c", "fail-d", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")
    monkeypatch.setitem(run.SCRIPTED, "scripted-test", commands)
    recorder = _Recorder()
    agent = run.make_agent("scripted-test", "", _Env(), tmp_path / "t.json", {"step_limit": 20}, brancher=recorder)
    assert agent.run(task="TASK")["exit_status"] == "Submitted"
    assert recorder.calls == [
        ("before_failure", 1, "user", "snap"),  # the state where the agent chose fail-a
        ("failure", 2, "user", None),  # after fail-a's observation; fail-b (turn 3) is too close
        ("failure", 5, "user", None),  # fail-c; fail-d (turn 6) is too close
    ]


def test_branch_teachers_every():
    specs = ["kimi=k@nebius", "ultra=u@baseten"]
    assert run.branch_teachers(specs, ["kimi=5"], 10) == specs
    assert run.branch_teachers(specs, ["kimi=5"], 11) == ["ultra=u@baseten"]
    assert run.branch_teachers(specs, None, 11) == specs and run.branch_teachers(None, None, 1) == []


def test_agent_branches_once_at_the_late_point(tmp_path, monkeypatch):
    monkeypatch.setitem(
        run.SCRIPTED, "scripted-test", ("ls", "ls", "ls", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")
    )
    recorder = _Recorder(late_after=2)
    agent = run.make_agent("scripted-test", "", _Env(), tmp_path / "t.json", {"step_limit": 20}, brancher=recorder)
    agent.run(task="TASK")
    assert [c[0] for c in recorder.calls] == ["late"]
