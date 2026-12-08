import json

from posttrain_broker.episode.label_probe import check, parse_teacher, pick_states, python_blocks, report

GOOD = "THOUGHT: write it.\n\n```mswea_bash_command\ncat <<'EOF' > train.py\nprint('hi')\nEOF\n```"
BAD_PY = "x\n\n```mswea_bash_command\ncat <<'EOF' > train.py\ndef f(:\n    pass\nEOF\n```"


def test_check_good_reply():
    c = check(GOOD)
    assert c["format_ok"] and c["bash_ok"] and c["python_ok"] and c["python_blocks"] == 1


def test_check_flags_broken_python_and_two_actions():
    assert check(BAD_PY)["python_ok"] is False
    two = GOOD + "\n\n```mswea_bash_command\nls\n```"
    assert check(two)["format_ok"] is False


def test_python_blocks_only_python_heredocs():
    assert python_blocks("cat <<'EOF' > notes.md\ndef f(:\nEOF") == []
    assert python_blocks("python3 - <<'PY'\nprint(1)\nPY") == ["print(1)"]


def test_check_bash_syntax_error():
    c = check("t\n\n```mswea_bash_command\nif then fi (\n```")
    assert c["format_ok"] and c["bash_ok"] is False


def test_parse_teacher():
    assert parse_teacher('u=a/B@baseten{"top_k":-1}') == ("u", "a/B", "baseten", {"top_k": -1})
    assert parse_teacher("k=m@nebius") == ("k", "m", "nebius", {})


def test_pick_states_follows_first_failure(tmp_path):
    ep = tmp_path / "pair1-kk_cap-base_vllm-s3001"
    ep.mkdir()
    obs = lambda rc: {"role": "user", "content": f"<returncode>{rc}</returncode>"}  # noqa: E731
    act = lambda i: {"role": "assistant", "content": f"a{i}"}  # noqa: E731
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "t"}]
    msgs += [act(0), obs(0), act(1), obs(1), act(2), obs(0)]
    (ep / "trajectory.json").write_text(json.dumps({"messages": msgs, "info": {}}))
    (ep / "result.json").write_text(json.dumps({"setting": "kk_cap", "uplift": 0.0}))
    states = pick_states([ep], 1, 30)
    assert [s["turn"] for s in states] == [2]
    assert "| student |" not in report([{"teacher": "x", "check": check(GOOD)}])
