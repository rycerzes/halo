import json

from posttrain_broker.episode import dagger_set
from posttrain_broker.episode.dagger_set import choose, harness_form, progress, runs_code, state_messages, target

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


def test_choose_orders_by_level_then_steps_then_nll_then_preference():
    ran = [step("cat > t.py"), step("python3 t.py")]
    trained = [step("python3 t.py", used={"optim_steps": 1})]
    slow = [step("budget"), step("python3 t.py", used={"optim_steps": 1})]
    assert choose({"kimi": trained, "ultra": ran}, "ultra") == ("kimi", {"kimi": 3, "ultra": 2})
    assert choose({"kimi": trained, "ultra": slow}, "ultra")[0] == "kimi"  # fewer steps to the milestone
    assert choose({"kimi": trained, "ultra": trained}, "ultra")[0] == "ultra"
    assert choose({"kimi": trained, "ultra": trained}, "ultra", {"kimi": 0.2, "ultra": 0.4})[0] == "kimi"
    assert choose({"kimi": trained, "ultra": trained}, "ultra", {"kimi": 0.2})[0] == "kimi"  # unscored loses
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


def test_target_closes_the_fence_keeps_reasoning_only_when_asked_and_refuses_teacher_names():
    message, why, cut = target({"content": "x\n\n```mswea_bash_command\nls", "reasoning": "think"}, False)
    assert (
        why == ""
        and not cut
        and message
        == {
            "role": "assistant",
            "content": "x\n\n```mswea_bash_command\nls\n```",
            "reasoning_content": "",
        }
    )
    assert (
        target({"content": "ok\n```mswea_bash_command\nls\n```", "reasoning": "think"}, True)[0]["reasoning_content"]
        == "think"
    )
    assert target({"content": "As Kimi, I will run it\n```mswea_bash_command\nls\n```"}, False)[0][
        "content"
    ].startswith("I will")
    assert target({"content": "Kimi said so\n```mswea_bash_command\nls\n```"}, False)[:2] == (None, "names_teacher")
    assert target({"content": "no action here"}, False)[:2] == (None, "no_action")


def test_harness_form_cuts_everything_after_the_action():
    reply = "Run it.\n```mswea_bash_command\nls\n```\n```<thought>\nDone.\n</thought>\n```\n<returncode>0</returncode>"
    assert harness_form(reply) == ("Run it.\n```mswea_bash_command\nls\n```", True)
    assert harness_form("Run it.\n```mswea_bash_command\nls\n```") == (
        "Run it.\n```mswea_bash_command\nls\n```",
        False,
    )
    message, why, cut = target({"content": reply}, False)
    assert cut and message["content"] == "Run it.\n```mswea_bash_command\nls\n```"


def test_target_refuses_a_pseudo_tag_wrapper_before_the_action():
    wrapped = "<reasoning>\nCheck it.\n</reasoning>\n```mswea_bash_command\nls\n```"
    assert target({"content": wrapped}, False)[:2] == (None, "tag_wrapper")
    lone = "<create a script>\n```mswea_bash_command\nls\n```"  # Lightning's own one-line headline: no wrapper
    assert target({"content": lone}, False)[1] == ""


def write_episode(results):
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
    trained = [{**step("python3 t.py", used={"optim_steps": 1}), "reasoning": "think"}]
    lines = [
        {"point": "failure", "turn": 1, "teacher": "kimi", "steps": trained},
        {"point": "failure", "turn": 1, "teacher": "ultra", "steps": [step("ls")]},
        {"point": "before_failure", "turn": 0, "teacher": "kimi", "steps": trained},
        {"point": "before_failure", "turn": 0, "teacher": "ultra", "steps": trained},
        {"point": "late", "turn": 1, "teacher": "ultra", "steps": trained},
    ]
    (episode / "branches.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n")


def run_main(monkeypatch, *args):
    monkeypatch.setattr("sys.argv", ["dagger_set", *map(str, args), "--test-fraction", "0"])
    dagger_set.main()


def test_main_keeps_ultra_reasoning_and_drops_kimi_rows_by_default(tmp_path, monkeypatch):
    write_episode(tmp_path / "results")
    run_main(monkeypatch, tmp_path / "out", tmp_path / "results")
    rows = [json.loads(x) for x in (tmp_path / "out" / "train.jsonl").read_text().splitlines()]
    assert [(r["point"], r["teacher"]) for r in rows] == [("before_failure", "ultra")]
    assert rows[0]["messages"][-1]["reasoning_content"] == "think"
    assert [m["content"] for m in rows[0]["messages"][:-1]] == ["s", "task"]
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary["stats"]["skipped_late"] == 1 and summary["stats"]["dropped_reasoning_policy/kimi"] == 1
    assert summary["pairs"] == {"kimi_better": 1, "tie_level3": 1} and summary["empty_reasoning_share"] == 0.0


def test_main_empty_reasoning_option_and_candidates_then_nll(tmp_path, monkeypatch):
    write_episode(tmp_path / "results")
    run_main(
        monkeypatch,
        tmp_path / "out",
        tmp_path / "results",
        "--other-reasoning",
        "empty",
        "--candidates",
        tmp_path / "cand",
    )
    rows = [json.loads(x) for x in (tmp_path / "out" / "train.jsonl").read_text().splitlines()]
    assert [(r["point"], r["teacher"], r["messages"][-1]["reasoning_content"]) for r in rows] == [
        ("failure", "kimi", ""),
        ("before_failure", "ultra", "think"),
    ]
    assert json.loads((tmp_path / "out" / "summary.json").read_text())["empty_reasoning_share"] == 0.5
    states = [json.loads(x) for x in (tmp_path / "cand" / "states.jsonl").read_text().splitlines()]
    labels = [json.loads(x) for x in (tmp_path / "cand" / "labels.jsonl").read_text().splitlines()]
    assert [s["state"] for s in states] == [
        "eval-st_kind-policy-s1:failure:1",
        "eval-st_kind-policy-s1:before_failure:0",
        "eval-st_kind-policy-s1:late:1",
    ]
    assert [(lab["state"].split(":")[1], lab["teacher"]) for lab in labels] == [
        ("failure", "kimi"),
        ("before_failure", "kimi"),
        ("before_failure", "ultra"),
        ("late", "ultra"),
    ]
    scores = tmp_path / "scores.jsonl"
    scores.write_text(
        "\n".join(
            json.dumps({"state": "eval-st_kind-policy-s1:before_failure:0", "teacher": t, "content_nll": v})
            for t, v in (("kimi", 0.1), ("ultra", 0.5))
        )
    )
    run_main(monkeypatch, tmp_path / "out2", tmp_path / "results", "--other-reasoning", "empty", "--nll", scores)
    rows = [json.loads(x) for x in (tmp_path / "out2" / "train.jsonl").read_text().splitlines()]
    assert [(r["point"], r["teacher"]) for r in rows] == [("failure", "kimi"), ("before_failure", "kimi")]


def test_rationalize_writes_hints_then_uses_matched_reasoning_and_pivot_lists_unlabelled(tmp_path, monkeypatch):
    write_episode(tmp_path / "results")
    run_main(
        monkeypatch,
        tmp_path / "out",
        tmp_path / "results",
        "--other-reasoning",
        "rationalize",
        "--rationalize",
        tmp_path / "rat",
    )
    hints = [json.loads(x) for x in (tmp_path / "rat" / "rationalize.jsonl").read_text().splitlines()]
    assert [(h["state"], h["action"]) for h in hints] == [("eval-st_kind-policy-s1:failure:1", "python3 t.py")]
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary["stats"]["dropped_no_rationale/kimi"] == 1
    reasons = tmp_path / "rationales.jsonl"
    reasons.write_text(json.dumps({"state": "eval-st_kind-policy-s1:failure:1", "reasoning": "mine"}) + "\n")
    run_main(
        monkeypatch,
        tmp_path / "out2",
        tmp_path / "results",
        "--other-reasoning",
        "rationalize",
        "--rationales",
        reasons,
    )
    rows = [json.loads(x) for x in (tmp_path / "out2" / "train.jsonl").read_text().splitlines()]
    assert [(r["teacher"], r["messages"][-1]["reasoning_content"]) for r in rows] == [
        ("kimi", "mine"),
        ("ultra", "think"),
    ]
    assert (tmp_path / "out2" / "pivot.jsonl").read_text() == ""


def test_pivot_lists_states_without_a_usable_label(tmp_path, monkeypatch):
    write_episode(tmp_path / "results")
    lines = [{"point": "failure", "turn": 1, "teacher": t, "steps": [step("ls")]} for t in ("kimi", "ultra")]
    (tmp_path / "results" / "eval-st_kind-policy-s1" / "branches.jsonl").write_text(
        "\n".join(json.dumps(x) for x in lines) + "\n"
    )
    run_main(monkeypatch, tmp_path / "out", tmp_path / "results")
    pivot = [json.loads(x) for x in (tmp_path / "out" / "pivot.jsonl").read_text().splitlines()]
    assert [(p["state"], len(p["prompt"])) for p in pivot] == [("eval-st_kind-policy-s1:failure:1", 4)]


def test_student_replies_train_the_students_own_reply_around_the_teachers_command(tmp_path, monkeypatch):
    write_episode(tmp_path / "results")
    run_main(
        monkeypatch, tmp_path / "out", tmp_path / "results", "--student-replies", "--rationalize", tmp_path / "rat"
    )
    hints = [json.loads(x) for x in (tmp_path / "rat" / "rationalize.jsonl").read_text().splitlines()]
    assert len(hints) == 2  # every chosen action, Ultra's too
    reasons = tmp_path / "rationales.jsonl"
    own = "Train now.\n```mswea_bash_command\npython3 t.py\n```\n<returncode>0</returncode>"
    reasons.write_text(
        "\n".join(
            [
                json.dumps({"state": hints[0]["state"], "reasoning": "mine", "content": own}),
                json.dumps(
                    {"state": hints[1]["state"], "reasoning": "mine", "content": "```mswea_bash_command\nls\n```"}
                ),
            ]
        )
        + "\n"
    )
    run_main(monkeypatch, tmp_path / "out2", tmp_path / "results", "--student-replies", "--rationales", reasons)
    rows = [json.loads(x) for x in (tmp_path / "out2" / "train.jsonl").read_text().splitlines()]
    assert [r["messages"][-1] for r in rows] == [
        {
            "role": "assistant",
            "content": "Train now.\n```mswea_bash_command\npython3 t.py\n```",
            "reasoning_content": "mine",
        }
    ]
    summary = json.loads((tmp_path / "out2" / "summary.json").read_text())
    assert summary["stats"]["dropped_student_action_differs"] == 1 and summary["stats"]["cut_after_action"] == 1
