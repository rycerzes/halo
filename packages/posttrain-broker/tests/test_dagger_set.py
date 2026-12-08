import json

from posttrain_broker.episode import dagger_set
from posttrain_broker.episode.dagger_set import choose, progress, runs_code, state_messages, target

OK = {"format_ok": True, "python_ok": True, "artefacts": []}


def step(action, returncode=0, used=None, check=OK, content=None):
    return {
        "action": action,
        "content": content or f"THOUGHT\n\n```mswea_bash_command\n{action}\n```",
        "check": check,
        "executed": {"returncode": returncode, "used": used or {}},
    }


def test_runs_code_tells_programs_from_reads():
    assert runs_code("python3 train.py") and runs_code("cd x && python -c 'print(1)'") and runs_code("bash run.sh")
    assert not runs_code("cat train.py") and not runs_code("ls -la; head samples.jsonl")
    assert not runs_code("cat <<'EOF' > train.py\nprint(1)\nEOF")


def test_progress_levels():
    assert progress([step("python3 t.py", used={"optim_steps": 2})]) == 3
    assert progress([step("cat > t.py"), step("python3 t.py", returncode=1, used={"dev_evals": 1})]) == 3
    assert progress([step("cat > t.py"), step("python3 t.py")]) == 2
    assert progress([step("python3 t.py"), step("python3 u.py", returncode=1)]) == 0  # failed after running code
    assert progress([step("ls"), step("cat x")]) == 1
    assert progress([step("python3 t.py", returncode=1), step("python3 t.py", used={"optim_steps": 1})]) == 0
    assert progress([{"action": None, "content": "no action"}]) == 0
    assert progress([step("python3 t.py", used={"optim_steps": 1}, check={**OK, "python_ok": False})]) == 0
    assert progress([]) == 0


def test_choose_prefers_the_higher_level_then_the_preferred_teacher():
    ran = [step("cat > t.py"), step("python3 t.py")]
    trained = [step("python3 t.py", used={"optim_steps": 1})]
    assert choose({"kimi": trained, "ultra": ran}, "ultra") == ("kimi", {"kimi": 3, "ultra": 2})
    assert choose({"kimi": trained, "ultra": trained}, "ultra")[0] == "ultra"
    assert choose({"kimi": [step("ls")], "ultra": [step("ls")]}, "ultra")[0] is None


def test_state_is_the_messages_before_the_decision():
    trajectory = {
        "info": {"config": {"model": {"history_chars": 0}}},
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "a0", "extra": {"x": 1}},
            {"role": "user", "content": "o0"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "o1"},
            {"role": "exit", "content": ""},
        ],
    }
    assert [m["content"] for m in state_messages(trajectory, 1)] == ["s", "task", "a0", "o0"]
    assert [m["content"] for m in state_messages(trajectory, 2)] == ["s", "task", "a0", "o0", "a1", "o1"]
    assert all("extra" not in m for m in state_messages(trajectory, 2))


def test_target_closes_the_fence_drops_reasoning_and_refuses_teacher_names():
    message, why = target({"content": "x\n\n```mswea_bash_command\nls", "reasoning": "think"}, "none")
    assert why == "" and message == {
        "role": "assistant",
        "content": "x\n\n```mswea_bash_command\nls\n```",
        "reasoning_content": "",
    }
    assert target({"content": "ok", "reasoning": "think"}, "teacher")[0]["reasoning_content"] == "think"
    assert target({"content": "As Kimi, I will run it"}, "none")[0]["content"].startswith("I will")
    assert target({"content": "Kimi said so"}, "none") == (None, "names_teacher")


def test_main_writes_rows_for_usable_labels(tmp_path, monkeypatch):
    results = tmp_path / "results"
    episode = results / "eval-st_kind-policy-s1"
    episode.mkdir(parents=True)
    (episode / "result.json").write_text(json.dumps({"setting": "st_kind"}))
    (episode / "trajectory.json").write_text(
        json.dumps(
            {
                "info": {"config": {"model": {"history_chars": 0}}},
                "messages": [
                    {"role": "system", "content": "s"},
                    {"role": "user", "content": "task"},
                    {"role": "assistant", "content": "a0"},
                    {"role": "user", "content": "<returncode>1</returncode>"},
                    {"role": "assistant", "content": "a1"},
                ],
            }
        )
    )
    trained = [step("python3 t.py", used={"optim_steps": 1})]
    lines = [
        {"point": "failure", "turn": 1, "teacher": "kimi", "steps": trained},
        {"point": "failure", "turn": 1, "teacher": "ultra", "steps": [step("ls")]},
        {"point": "late", "turn": 1, "teacher": "ultra", "steps": trained},
    ]
    (episode / "branches.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    out = tmp_path / "out"
    monkeypatch.setattr("sys.argv", ["dagger_set", str(out), str(results), "--test-fraction", "0"])
    dagger_set.main()
    rows = [json.loads(x) for x in (out / "train.jsonl").read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["teacher"] == "kimi" and rows[0]["point"] == "failure"
    assert [m["content"] for m in rows[0]["messages"][:-1]] == ["s", "task", "a0", "<returncode>1</returncode>"]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["stats"]["skipped_late"] == 1 and summary["pairs"] == {"kimi_better": 1}
