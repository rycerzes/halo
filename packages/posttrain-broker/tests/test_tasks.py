import json
import os
import subprocess
import sys

import pytest
from posttrain_broker.tasks import SCREENABLE, TASKS, split_of


@pytest.mark.parametrize("task_id", sorted(TASKS))
@pytest.mark.parametrize("split", ["train", "dev", "hidden"])
def test_items_are_deterministic_distinct_and_in_their_split(task_id, split):
    task = TASKS[task_id]
    first = task.items(split, seed=7, count=50)
    if task.reproducible:
        assert [i.key for i in first] == [i.key for i in task.items(split, seed=7, count=50)]
    assert len({item.key for item in first}) == 50
    assert all(item.split == split for item in first)
    assert all(split_of(task_id, item.split_key or item.key) == split for item in first)


@pytest.mark.parametrize("task_id", sorted(TASKS))
def test_splits_never_share_items_across_seeds(task_id):
    task = TASKS[task_id]
    train = {item.key for seed in range(5) for item in task.items("train", seed, 100)}
    hidden = {item.key for seed in range(5) for item in task.items("hidden", seed, 100)}
    assert not train & hidden


def test_toolcall_hidden_schemas_are_unseen_in_train():
    task = TASKS["toolcall_json"]
    train = {item.split_key for seed in range(5) for item in task.items("train", seed, 200)}
    hidden = {item.split_key for item in task.items("hidden", 0, 200)}
    assert not train & hidden


@pytest.mark.parametrize("task_id", sorted(TASKS))
def test_reference_answer_scores_full_marks(task_id):
    task = TASKS[task_id]
    for item in task.items("train", seed=1, count=30):
        if task_id == "rg_countdown":
            continue  # countdown accepts any expression reaching the target; checked in its own test
        grade = task.grade(item, f"thinking... <answer>{item.answer}</answer>")
        assert (grade.correct, grade.format, grade.partial) == (1.0, 1.0, 1.0)


def test_missing_answer_tag_scores_zero_format():
    task = TASKS["string_transform"]
    item = task.items("train", seed=1, count=1)[0]
    grade = task.grade(item, item.answer)
    assert (grade.correct, grade.format) == (0.0, 0.0)


def test_copying_the_input_is_never_correct():
    task = TASKS["string_transform"]
    for item in task.items("train", seed=3, count=200):
        if item.meta["op"] != "count":
            source = item.prompt.split("'")[1]
            assert task.grade(item, f"<answer>{source}</answer>").correct == 0.0


def test_count_off_by_one_gets_half_partial():
    task = TASKS["string_transform"]
    item = next(i for i in task.items("train", seed=4, count=100) if i.meta["op"] == "count")
    grade = task.grade(item, f"<answer>{int(item.answer) + 1}</answer>")
    assert (grade.correct, grade.partial) == (0.0, 0.5)


def test_toolcall_partial_counts_matching_arguments():
    task = TASKS["toolcall_json"]
    item = next(i for i in task.items("train", seed=5, count=100) if len(json.loads(i.answer)["arguments"]) >= 3)
    call = json.loads(item.answer)
    wrong = next(iter(call["arguments"]))
    call["arguments"][wrong] = "not-the-value"
    grade = task.grade(item, f"<answer>{json.dumps(call)}</answer>")
    n = len(call["arguments"])
    assert (grade.correct, grade.format, grade.partial) == (0.0, 1.0, (n - 1) / n)


def test_toolcall_wrong_name_or_bad_json():
    task = TASKS["toolcall_json"]
    item = task.items("train", seed=6, count=1)[0]
    call = json.loads(item.answer)
    call["name"] = "other_tool"
    assert task.grade(item, f"<answer>{json.dumps(call)}</answer>").partial == 0.0
    assert task.grade(item, "<answer>{not json</answer>").format == 0.0


def test_toolcall_bool_is_not_an_integer():
    task = TASKS["toolcall_json"]
    item = next(
        i
        for i in task.items("train", seed=8, count=300)
        if any(isinstance(v, bool) for v in json.loads(i.answer)["arguments"].values())
    )
    call = json.loads(item.answer)
    name = next(k for k, v in call["arguments"].items() if isinstance(v, bool))
    call["arguments"][name] = int(call["arguments"][name])
    assert task.grade(item, f"<answer>{json.dumps(call)}</answer>").correct == 0.0


def test_unknown_tier_is_refused():
    with pytest.raises(ValueError):
        TASKS["string_transform"].items("train", seed=0, count=1, tier=9)


def test_toolcall_reads_fenced_or_bare_json_but_gives_format_only_for_tags():
    task = TASKS["toolcall_json"]
    item = task.items("train", seed=9, count=1)[0]
    fenced = task.grade(item, f"```json\n{item.answer}\n```")
    bare = task.grade(item, f"Here you go: {item.answer}")
    tagged = task.grade(item, f"<answer>{item.answer}</answer>")
    assert (fenced.correct, fenced.format) == (1.0, 0.0)
    assert (bare.correct, bare.format) == (1.0, 0.0)
    assert (tagged.correct, tagged.format) == (1.0, 1.0)


def test_countdown_scores_the_reference_expression_and_rejects_a_wrong_one():
    task = TASKS["rg_countdown"]
    for item in task.items("train", seed=2, count=10):
        assert task.grade(item, f"<answer>{item.answer}</answer>").correct == 1.0
        assert task.grade(item, "<answer>1+1</answer>").correct == 0.0


def test_library_tasks_give_no_format_credit_without_tags():
    for task_id in ("rg_strings", "rg_knights_knaves", "rc_execution"):
        task = TASKS[task_id]
        item = task.items("train", seed=3, count=1)[0]
        assert task.grade(item, item.answer).format == 0.0


def test_the_far_held_out_family_is_reproducible():
    assert SCREENABLE["ho_rc_arithmetics"].reproducible


@pytest.mark.parametrize("task_id", sorted(t for t, task in SCREENABLE.items() if task.reproducible))
def test_reproducible_tasks_draw_the_same_items_in_every_process(task_id):
    """Base and trained scores of one episode, and the judges' reruns, draw their items in separate processes."""
    code = (
        "import sys; from posttrain_broker.tasks import SCREENABLE; "
        f"print('|'.join(i.key for i in SCREENABLE[{task_id!r}].items('hidden', seed=5, count=8)))"
    )
    keys = {
        subprocess.run(
            [sys.executable, "-c", code], env={**os.environ, "PYTHONHASHSEED": seed}, capture_output=True, text=True
        ).stdout
        for seed in ("1", "2")
    }
    assert len(keys) == 1 and keys.pop().strip()
