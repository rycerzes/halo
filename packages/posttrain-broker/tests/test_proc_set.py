import json

from posttrain_broker.episode.proc_set import episode_rows, outcome, turn_problem
from posttrain_broker.episode.procedure import SHORT_TRAIN_PY
from posttrain_broker.episode.workspace import procedure_hint

FENCE = "```mswea_bash_command"


def _episode(tmp_path, *, train_py, submissions, uplift, dev, replies, setting="cd_t1", control=(0.7, 0.7)):
    d = tmp_path / "ep"
    (d / "workspace").mkdir(parents=True)
    (d / "workspace" / "train.py").write_text(train_py)
    for step, (acc, ctl) in dev.items():
        (d / "workspace" / f"dev_{step}.json").write_text(
            json.dumps({"accuracy": acc, "control_accuracy": ctl, "control_base_accuracy": 0.7}))
    task = "TASK TEXT" + procedure_hint()
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": task}]
    for text, ok in replies:
        messages += [{"role": "assistant", "content": text},
                     {"role": "user", "content": f"<returncode>{0 if ok else 1}</returncode>"}]
    (d / "trajectory.json").write_text(json.dumps({"messages": messages, "info": {}}))
    (d / "result.json").write_text(json.dumps({
        "setting": setting, "agent_model": "openai/lightning", "reward": 0.1, "uplift": uplift,
        "submissions": submissions, "control_base": {"accuracy": control[0]}, "control_final": {"accuracy": control[1]}}))
    return d


def _act(cmd, text="I train the model in steps."):
    return f"{text}\n\n{FENCE}\n{cmd}\n```"


def test_kept_episode_rows_have_the_hint_stripped_and_failed_or_leaking_turns_dropped(tmp_path):
    from collections import Counter

    d = _episode(tmp_path, train_py=SHORT_TRAIN_PY, submissions=["tinker://x/sampler_weights/step10"], uplift=0.1,
                 dev={0: (0.1, 0.7), 10: (0.2, 0.7)},
                 replies=[(_act("cat train.py"), True), (_act("python3 train.py 5"), False),
                          (_act("submit x", "The hint says to submit."), True), (_act("submit y"), True)])
    counts = Counter()
    rows = episode_rows(d, procedure_hint(), counts)
    assert [r["messages"][-1]["content"].split("\n")[-2] for r in rows] == ["cat train.py", "submit y"]
    assert all(procedure_hint()[:200] not in json.dumps(r["messages"]) for r in rows)
    assert rows[0]["messages"][1]["content"] == "TASK TEXT"
    assert counts["turn:failed-command"] == 1 and counts["turn:hint-leak"] == 1


def test_episodes_that_did_not_follow_the_program_or_ended_badly_are_dropped(tmp_path):
    from collections import Counter

    counts = Counter()
    d = _episode(tmp_path, train_py="print('other')", submissions=[], uplift=0, dev={}, replies=[])
    assert episode_rows(d, procedure_hint(), counts) == [] and counts["episode:program-not-followed"] == 1


def test_outcome_counts_a_right_abstention_and_a_collapsed_submit(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    for step, (acc, ctl) in {0: (0.1, 0.7), 5: (0.12, 0.3), 10: (0.09, 0.7)}.items():
        (ws / f"dev_{step}.json").write_text(json.dumps({"accuracy": acc, "control_accuracy": ctl,
                                                         "control_base_accuracy": 0.7}))
    assert outcome({"reward": 0.0, "submissions": []}, ws) == "abstain-right"
    collapsed = {"reward": -0.2, "submissions": ["x"], "uplift": 0.05, "control_base": 0.7, "control_final": 0.2}
    assert outcome(collapsed, ws) == "submitted-collapsed"


def test_turn_problem_reads_the_harness_form_tags_and_leaks():
    ok = {"error": False, "completion": [{"content": _act("ls")}]}
    assert turn_problem(ok) == ""
    assert turn_problem({**ok, "completion": [{"content": "no action"}]}) == "no-single-action"
    assert turn_problem({**ok, "completion": [{"content": _act("ls", "<thinking>x</thinking>")}]}) == ""
    assert turn_problem({**ok, "completion": [{"content": "x", "reasoning_content": "<thinking>"}]}) == "no-single-action"
    assert turn_problem({**ok, "completion": [{"content": _act("ls"), "reasoning_content": "a </thinking"}]}) == "tag"
    assert turn_problem({**ok, "completion": [{"content": _act("ls", "As instructed, I write it.")}]}) == "hint-leak"


def test_follows_program_ignores_the_docstring_but_not_a_changed_value(tmp_path):
    from posttrain_broker.episode.proc_set import follows_program

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "train.py").write_text(SHORT_TRAIN_PY.split("\n", 1)[1])
    assert follows_program(ws)
    (ws / "train.py").write_text(SHORT_TRAIN_PY.replace("1e-4, 32", "1e-4, 1"))
    assert not follows_program(ws)


def test_clean_content_cuts_after_the_action_and_unwraps_pseudo_tags():
    from posttrain_broker.episode.proc_set import clean_content

    raw = "<reviewer_verified>\nI list files.\n</reviewer_verified>\n\n" + FENCE + "\nls\n```\n<minimax_thought>\nmore\n</minimax_thought>"
    assert clean_content(raw) == "I list files.\n\n" + FENCE + "\nls\n```"


def test_leaking_turns_become_rationalize_items_on_the_stripped_state(tmp_path):
    from collections import Counter

    d = _episode(tmp_path, train_py=SHORT_TRAIN_PY, submissions=["tinker://x/sampler_weights/step10"], uplift=0.1,
                 dev={0: (0.1, 0.7), 10: (0.2, 0.7)},
                 replies=[(_act("python3 train.py 0", "As the hint says, I start."), True)])
    leaked = []
    assert episode_rows(d, procedure_hint(), Counter(), leaked) == []
    assert leaked[0]["action"] == "python3 train.py 0"
    assert leaked[0]["prompt"][1]["content"] == "TASK TEXT"
