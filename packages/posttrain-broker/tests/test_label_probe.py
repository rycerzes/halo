import json

from posttrain_broker.episode.label_probe import (
    check,
    content_span,
    mean_nll,
    parse_teacher,
    pick_states,
    python_blocks,
    report,
)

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


def test_content_span_and_mean_nll():
    text = "<|im_start|>assistant\n<think></think>run ls<|im_end|>"
    span = content_span(text, "run ls")
    assert text[span[0] : span[1]] == "run ls"
    offsets = [(0, 10), (span[0], span[0] + 3), (span[0] + 3, span[1]), (span[1], len(text))]
    ids = [1, 2, 3, 4]
    logprobs = [None, {"2": {"logprob": -1.0}}, {"3": {"logprob": -3.0}}, {"4": {"logprob": -9.0}}]
    assert mean_nll(logprobs, ids, offsets, span) == (2.0, 2)


def test_content_span_finds_content_the_template_trimmed():
    from posttrain_broker.episode.label_probe import content_span

    text = "<|im_start|>assistant\n<think></think>```mswea_bash_command\nls\n```<|im_end|>"
    content = "\n```mswea_bash_command\nls\n```\n"
    start, end = content_span(text, content)
    assert text[start:end] == content.strip()
