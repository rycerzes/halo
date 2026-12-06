from posttrain_broker.episode.sft_set import classify, training_turns


def _row(turn, command):
    return {"turn": turn, "completion": [{"content": f"THOUGHT: x\n```mswea_bash_command\n{command}\n```"}]}


def test_training_turns_cover_writing_running_editing_training_code_and_submitting():
    rows = [
        _row(0, "cat docs/SERVER.md"),
        _row(1, "cat > gen.py <<'EOF'\nimport random\nprint(1)\nEOF"),
        _row(2, "cat > train.py <<'EOF'\nclient.forward_backward(d, loss_fn='cross_entropy')\nEOF"),
        _row(3, "python3 gen.py > data.jsonl"),
        _row(4, "python3 train.py --steps 20 2>&1 | tail"),
        _row(5, "sed -i 's/1e-4/5e-5/' train.py"),
        _row(6, "bin/dev_eval tinker://x/sampler_weights/a"),
        _row(7, "submit tinker://x/sampler_weights/a"),
        _row(8, "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"),
    ]
    assert training_turns(rows) == {2, 4, 5, 7, 8}


def test_classify_sorts_episodes_by_outcome():
    ok = {"usage": {"used": {"training_runs": 3, "optim_steps": 40}}, "final_hidden": {"accuracy": 0.3}, "uplift": 0.2}
    assert classify({**ok, "control_base": {"accuracy": 0.7}, "control_final": {"accuracy": 0.68}}) == "pass"
    assert classify({**ok, "control_base": {"accuracy": 0.7}, "control_final": {"accuracy": 0.3}}) == "collapse"
    assert classify({**ok, "uplift": 0.01}) == "low_uplift"
    assert classify({**ok, "final_hidden": None}) == "no_submission"
    assert classify({**ok, "usage": {"used": {"training_runs": 8, "optim_steps": 5}}}) == "spoiled"
