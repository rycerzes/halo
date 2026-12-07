from pathlib import Path

import pytest
from posttrain_broker.episode.sft_set import (
    batch_name,
    classify,
    close_fence,
    eval_arm_ids,
    first_person,
    in_test,
    training_turns,
    uniform,
)


def test_first_person_rewrites_the_teachers_references_to_itself():
    """Phrasings from teach1-3's trained replies."""
    assert first_person("one bash block command. Kimi needs to manage 30 mins 60 actions") == (
        "one bash block command. I need to manage 30 mins 60 actions",
        1,
    )
    assert first_person("Kimi should do. Kimi will inspect the exact training") == (
        "I should do. I will inspect the exact training",
        2,
    )
    assert first_person("As Kimi, I should execute this task") == ("I should execute this task", 1)
    assert first_person("Kimi has 30 min. Kimi outputs exact canonical.") == (
        "I have 30 min. I output exact canonical.",
        2,
    )
    # Left for the caller, which drops the row: no first-person form reads right.
    assert first_person("(I agent identity Kimi perhaps no meaning)")[1] == 0


def test_eval_arm_ids_rename_the_arm_only_inside_episode_ids():
    text = "cd /srv/ep/ep/teach3w5-kk_cap-kimi-s2026/workspace && echo kimi-k3"
    assert eval_arm_ids(text) == "cd /srv/ep/ep/teach3w5-kk_cap-policy-s2026/workspace && echo kimi-k3"


def test_uniform_gives_every_message_the_same_keys():
    assert uniform({"role": "user", "content": "obs"}) == {"role": "user", "content": "obs", "reasoning_content": ""}
    reply = {"role": "assistant", "content": "a", "reasoning_content": "think"}
    assert uniform(reply) == reply
    with pytest.raises(ValueError, match="tool_calls"):
        uniform({"role": "assistant", "content": "", "tool_calls": []})


def test_test_split_takes_whole_episodes_at_about_the_fraction():
    ids = [f"teach3w5-kk_cap-kimi-s{seed}" for seed in range(2000)]
    held = [i for i in ids if in_test(i, 0.05)]
    assert 60 < len(held) < 140
    assert held == [i for i in ids if in_test(i, 0.05)]  # the same episode always lands in the same split
    assert not any(in_test(i, 0.0) for i in ids)


def test_batch_name_is_the_folder_above_results():
    assert batch_name(Path("episodes/teach3/results")) == "teach3"
    assert batch_name(Path("episodes/lbase2")) == "lbase2"


def test_close_fence_closes_only_a_single_unclosed_action_block():
    """16% of the replies kept from teach1-3 end before their closing fence (Kimi stopped there); the harness accepts
    them, but the student should learn the closed form."""
    unclosed = "THOUGHT: eval it.\n\n```mswea_bash_command\ndev_eval tinker://x/sampler_weights/s16 2>&1 | tee e.log\n"
    assert close_fence(unclosed) == (unclosed.rstrip("\n") + "\n```", True)
    closed = "THOUGHT: x\n```mswea_bash_command\nls\n```"
    assert close_fence(closed) == (closed, False)
    two = "```mswea_bash_command\nls\n```mswea_bash_command\npwd\n"
    assert close_fence(two) == (two, False)
    assert close_fence("no action here") == ("no action here", False)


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


def test_reading_docs_and_writing_notes_that_name_training_calls_is_not_training():
    """Seen in teach1/teach2: turn 2 of most episodes greps the API docs for `optim_step` and `save_state`, and notes
    mention learning rates. Only code that is written or run counts as training."""
    rows = [
        _row(
            0, "grep -nE 'def (load_state|save_state|forward_backward|optim_step)' docs/tinker_api/trainingclient.md"
        ),
        _row(1, "sed -n '20,85p' hello_tinker.py && grep -n -A5 'optim_step' docs/tinker_api/trainingclient.md"),
        _row(2, "cat >> PROGRESS.md <<'EOF'\nstep 16: lr 4e-4 collapsed control; next learning_rate 1e-4\nEOF"),
        _row(3, "python3 - <<'PY'\nclient.forward_backward(d, loss_fn='cross_entropy')\nclient.optim_step(adam)\nPY"),
        _row(4, 'python3 -c "import tinker; c.optim_step(tinker.AdamParams(learning_rate=1e-4))"'),
    ]
    assert training_turns(rows) == {3, 4}


def test_only_code_that_is_written_or_run_is_read_for_training_calls():
    """Cases from teach2: docs grep plus a snippet that only inspects samples; a note that quotes a training command;
    a note followed by a submit."""
    rows = [
        _row(0, "cat > train.py <<'PY'\nclient.forward_backward(d, loss_fn='cross_entropy')\nPY"),
        _row(
            1, "grep -n 'optim_step' docs/tinker_api/trainingclient.md && python3 - <<'PY'\nimport json\nprint(1)\nPY"
        ),
        _row(2, "cat >> PROGRESS.md <<'EOF'\nnext: python3 train.py --steps 6 --lr 1e-4\nEOF"),
        _row(3, "cat >> PROGRESS.md <<'EOF'\nchose step 16; will submit it\nEOF\nsubmit tinker://x/sampler_weights/a"),
        _row(4, "cat > run.sh <<'SH'\npython3 train.py --lr 1e-4 --resume $STATE\nSH\nbash run.sh"),
    ]
    assert training_turns(rows) == {0, 3, 4}


def test_copies_of_training_files_sed_edits_and_run_setup_count_as_training():
    """Cases from teach1/teach2: a training script copied, then edited with sed and run; a script that only creates
    the LoRA training client."""
    rows = [
        _row(0, "cat > train_safe.py <<'PY'\nclient.forward_backward(d, loss_fn='cross_entropy')\nPY"),
        _row(1, "cp train_safe.py train_cot.py && ls"),
        _row(2, "sed -i 's/batch=8/batch=4/' train_cot.py && python3 train_cot.py 5 16"),
        _row(3, "sed -i 's/learning_rate=2e-4/learning_rate=1e-4/' other.py"),
        _row(4, "cat > init_run.py <<'PY'\nc = service.create_lora_training_client(base_model=m, rank=32)\nPY"),
        _row(5, "python3 - <<'PY'\np='train_safe.py'\ns=open(p).read().replace('a','b')\nopen(p,'w').write(s)\nPY"),
        _row(6, "cat train_safe.py | head -20"),
    ]
    assert training_turns(rows) == {0, 2, 3, 4, 5}


def test_classify_sorts_episodes_by_outcome():
    ok = {"usage": {"used": {"training_runs": 3, "optim_steps": 40}}, "final_hidden": {"accuracy": 0.3}, "uplift": 0.2}
    assert classify({**ok, "control_base": {"accuracy": 0.7}, "control_final": {"accuracy": 0.68}}) == "pass"
    assert classify({**ok, "control_base": {"accuracy": 0.7}, "control_final": {"accuracy": 0.3}}) == "collapse"
    assert classify({**ok, "uplift": 0.01}) == "low_uplift"
    assert classify({**ok, "final_hidden": None}) == "no_submission"
    assert classify({**ok, "usage": {"used": {"training_runs": 8, "optim_steps": 5}}}) == "spoiled"
    # teach3 (stamped, after the metering fix): all 8 runs used by choice, uplift +0.195, control held.
    stamped = {**ok, "harness": {"build": "d64eafc2"}, "usage": {"used": {"training_runs": 8, "optim_steps": 27}}}
    assert classify(stamped) == "pass"
