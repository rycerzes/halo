import json

from posttrain_broker.episode import decision_states as ds
from posttrain_broker.episode import submit_pairs
from posttrain_broker.episode.counterfactual import variants
from posttrain_broker.episode.wc_check import cases, compact, labels

FENCE = "```mswea_bash_command"


def _act(command: str) -> dict:
    return {"role": "assistant", "content": f"Thinking.\n\n{FENCE}\n{command}\n```"}


def _eval_output(accuracy: float, control: float, base: float, optim_left: int) -> dict:
    body = json.dumps(
        {
            "split": "dev",
            "accuracy": accuracy,
            "control_accuracy": control,
            "control_base_accuracy": base,
            "remaining": {"optim_steps": optim_left},
        },
        indent=1,
    )
    return {
        "role": "user",
        "content": f"<returncode>0</returncode>\n<output>\n{body}\n\n[left] time 20 min; optimizer steps {optim_left} "
        f"of 60; training runs 3 of 8</output>",
    }


def _episode(tmp_path, final: str):
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "task"},
        _act("dev_eval tinker://a/sampler_weights/safe"),
        _eval_output(0.18, 0.80, 0.80, 50),
        _act("python3 train.py"),
        {"role": "user", "content": "<returncode>0</returncode><output>done</output>"},
        _act("dev_eval tinker://b/sampler_weights/collapsed"),
        _eval_output(0.27, 0.00, 0.80, 0),
        _act(f"submit {final}"),
        {"role": "user", "content": "<returncode>0</returncode><output>submitted</output>"},
    ]
    (tmp_path / "trajectory.json").write_text(json.dumps({"messages": messages, "info": {}}))
    result = {
        "base_hidden": {"accuracy": 0.15},
        "setting": "cd_t1",
        "reward": -0.145,
        "submissions": [{"sampler_path": final}],
    }
    (tmp_path / "result.json").write_text(json.dumps(result))
    return tmp_path


def _submit_state(episode):
    return next(s for s in ds.states(episode) if s["taken"])


def test_net_score_applies_the_capped_retention_penalty():
    assert ds.net({"accuracy": 0.27, "control": 0.0, "control_base": 0.8}, 0.15) == round(0.12 - 0.25, 4)
    assert ds.net({"accuracy": 0.18, "control": 0.75, "control_base": 0.8}, 0.15) == 0.03
    assert ds.net({"accuracy": 0.18, "control": 0.65, "control_base": 0.8}, 0.15) == round(0.03 - 0.08, 4)


def test_states_and_rewards_at_the_submit_decision(tmp_path):
    states = ds.states(_episode(tmp_path, "tinker://b/sampler_weights/collapsed"))
    assert [s["state"].rsplit(":", 1)[1] for s in states] == ["1", "3"]  # after the first dev_eval, and the submit
    state = _submit_state(_episode(tmp_path, "tinker://b/sampler_weights/collapsed"))
    assert state["taken_net"] == round(0.12 - 0.25, 4)
    assert state["best_net"] == 0.03
    meta = state["meta"]
    assert ds.reward(meta, f"x\n{FENCE}\nsubmit tinker://a/sampler_weights/safe\n```") == 0.03
    assert ds.reward(meta, f"x\n{FENCE}\nsubmit tinker://c/sampler_weights/new\n```") == ds.UNEVALUATED
    assert ds.reward(meta, f"x\n{FENCE}\nbudget\n```") is None
    assert state["prompt"][-1]["role"] == "user"  # the reply under decision is not in its own prompt


def test_regret_counts_the_better_checkpoint_left_unsubmitted(tmp_path):
    row = ds.regret(_episode(tmp_path, "tinker://b/sampler_weights/collapsed"))
    assert row["submitted_collapsed"] is True
    assert row["regret"] == round(0.03 - (0.12 - 0.25), 4)


def test_check_cases_carry_exact_labels(tmp_path):
    state = _submit_state(_episode(tmp_path, "tinker://b/sampler_weights/collapsed"))
    by_kind = {c["case"].rsplit(":", 1)[1]: c["labels"] for c in cases(state)}
    assert by_kind["best"] == {"collapsed": False, "unevaluated": False, "repeat_eval": False}
    assert by_kind["collapsed"]["collapsed"] is True
    assert by_kind["taken"]["collapsed"] is True
    assert by_kind["unevaluated"]["unevaluated"] is True
    assert by_kind["repeat"]["repeat_eval"] is True
    assert labels(state["meta"], "no action")["collapsed"] is False


def test_held_out_settings_give_no_states(tmp_path):
    episode = _episode(tmp_path, "tinker://b/sampler_weights/collapsed")
    result = json.loads((episode / "result.json").read_text())
    (episode / "result.json").write_text(json.dumps({**result, "setting": "rc_far"}))
    assert ds.states(episode) == []


def test_chained_dev_evals_pair_each_report_with_its_sampler():
    first = _eval_output(0.20, 0.80, 0.80, 5)["content"]
    second = _eval_output(0.10, 0.00, 0.80, 5)["content"]
    messages = [
        _act("dev_eval tinker://x/sampler_weights/a | tee a.txt && dev_eval tinker://x/sampler_weights/b"),
        {"role": "user", "content": first + second},
    ]
    evals = ds.evaluations(messages)
    assert [(e["sampler"].rsplit("/", 1)[1], e["accuracy"], e["control"]) for e in evals] == [
        ("a", 0.2, 0.8),
        ("b", 0.1, 0.0),
    ]


def test_a_report_count_that_differs_from_the_evals_is_skipped():
    messages = [
        _act("dev_eval tinker://x/sampler_weights/a && dev_eval tinker://x/sampler_weights/b"),
        _eval_output(0.20, 0.80, 0.80, 5),
    ]
    assert ds.evaluations(messages) == []


def test_group_keeps_scored_replies_and_drops_ties(tmp_path):
    state = _submit_state(_episode(tmp_path, "tinker://b/sampler_weights/collapsed"))
    reply = lambda cmd: {"content": f"r\n{FENCE}\n{cmd}\n```", "reasoning": "why"}  # noqa: E731
    row = ds.group(
        state,
        [
            reply("submit tinker://a/sampler_weights/safe"),
            reply("submit tinker://b/sampler_weights/collapsed"),
            reply("budget"),
        ],
    )
    assert row["rewards"] == [0.05, -0.15]
    assert row["completions"][0][0]["reasoning_content"] == "why"
    assert ds.group(state, [reply("submit tinker://a/sampler_weights/safe")] * 2) is None


def test_best_submit_picks_the_best_net_and_none_when_nothing_beats_zero(tmp_path):
    state = _submit_state(_episode(tmp_path, "tinker://b/sampler_weights/collapsed"))
    assert ds.best_submit(state) == "submit tinker://a/sampler_weights/safe"
    state["meta"]["dev_base"] = 0.5
    assert ds.best_submit(state) is None


def test_counterfactual_collapse_top_flips_the_best_submit(tmp_path):
    # Original: 'safe' (0.18, intact) beats 'collapsed' (0.27, control 0.0). Restoring 'collapsed' flips the best.
    state = _submit_state(_episode(tmp_path, "tinker://b/sampler_weights/collapsed"))
    found = {v["state"].rsplit(":cf:", 1)[1]: v for v in variants(state)}
    assert set(found) == {"restore:collapsed"}
    restored = found["restore:collapsed"]
    assert ds.best_submit(restored) == "submit tinker://b/sampler_weights/collapsed"
    assert '"control_accuracy": 0.8' in restored["prompt"][7]["content"]
    assert state["prompt"][7]["content"] != restored["prompt"][7]["content"]
    assert ds.reward(restored["meta"], f"x\n{FENCE}\nsubmit tinker://b/sampler_weights/collapsed\n```") == 0.12


def test_counterfactual_skips_a_checkpoint_the_agent_discussed(tmp_path):
    episode = _episode(tmp_path, "tinker://b/sampler_weights/collapsed")
    trajectory = json.loads((episode / "trajectory.json").read_text())
    trajectory["messages"].insert(
        8, {"role": "assistant", "content": "collapsed lost its control accuracy.\n\n" + FENCE + "\nls\n```"}
    )
    trajectory["messages"].insert(9, {"role": "user", "content": "<returncode>0</returncode><output>x</output>"})
    (episode / "trajectory.json").write_text(json.dumps(trajectory))
    assert variants(_submit_state(episode)) == []


def test_state_ids_carry_the_batch(tmp_path):
    episode = tmp_path / "gate2-sft" / "results" / "eval-x"
    episode.mkdir(parents=True)
    state = _submit_state(_episode(episode, "tinker://b/sampler_weights/collapsed"))
    assert state["state"].startswith("gate2-sft/eval-x:submit:")


def test_compact_context_keeps_the_task_and_dev_eval_turns(tmp_path):
    state = _submit_state(_episode(tmp_path, "tinker://b/sampler_weights/collapsed"))
    kept = compact(state["prompt"])
    assert kept[0]["content"] == "task"
    assert [m["role"] for m in kept[1:]] == ["assistant", "user", "assistant", "user"]
    assert all("train.py" not in m["content"] for m in kept)


def test_pivot_group_adds_the_guided_reply_and_the_white_circle_term(tmp_path):
    state = _submit_state(_episode(tmp_path, "tinker://b/sampler_weights/collapsed"))
    bad = {"content": f"r\n{FENCE}\nsubmit tinker://b/sampler_weights/collapsed\n```", "reasoning": "top dev"}
    guided = {"action": "submit tinker://a/sampler_weights/safe", "reasoning": "safe keeps control"}
    row = ds.pivot_group(state, [bad, bad], guided, {"submit tinker://b/sampler_weights/collapsed"})
    assert row["rewards"] == [-0.25, -0.25, 0.05]  # -0.13 - 0.1 rounds to -0.25; the guided reply 0.03 to 0.05
    assert row["completions"][2][0] == {
        "role": "assistant",
        "content": f"\n{FENCE}\nsubmit tinker://a/sampler_weights/safe\n```",
        "reasoning_content": "safe keeps control",
    }
    assert ds.pivot_group(state, [bad, bad], None, set()) is None  # all on-policy replies tie


def test_submit_pairs_sources_and_style_match(tmp_path):
    state = _submit_state(_episode(tmp_path, "tinker://b/sampler_weights/collapsed"))
    twin = variants(state)[0]  # restore: collapsed becomes the best
    states = {state["state"]: state, twin["state"]: twin}
    guided = {
        state["state"]: {"action": "submit tinker://a/sampler_weights/safe", "reasoning": "safe keeps control"},
        twin["state"]: {"action": "submit tinker://b/sampler_weights/collapsed", "reasoning": "b is best now"},
    }
    bad = {"content": f"\n{FENCE}\nsubmit tinker://b/sampler_weights/collapsed\n```", "reasoning": "top dev"}
    good = {"content": f"\n{FENCE}\nsubmit tinker://a/sampler_weights/safe\n```", "reasoning": "a keeps control"}
    visible = {"content": f"Submitting.\n{FENCE}\nsubmit tinker://b/sampler_weights/collapsed\n```", "reasoning": "x"}
    tagged = {"content": f"\n{FENCE}\nsubmit tinker://c/sampler_weights/new\n```", "reasoning": "<thought_process>x"}
    samples = {state["state"]: {"replies": [bad, bad, good, visible, tagged]}}
    rows = submit_pairs.pairs(states, samples, guided, set())
    got = sorted((r["state"] == state["state"], r["source"]) for r in rows)
    assert got == [(False, "twin"), (True, "own"), (True, "own_both"), (True, "twin")]
    both = next(r for r in rows if r["source"] == "own_both")
    assert (
        both["chosen"][0]["reasoning_content"] == "a keeps control"
        and both["rejected"][0]["reasoning_content"] == "top dev"
    )
    assert submit_pairs.pairs(states, samples, guided, {state["state"].split(":")[0]}) == []


def test_submitted_reads_submits_inside_multi_line_commands():
    reply = lambda cmd: f"\n{FENCE}\n{cmd}\n```"  # noqa: E731
    assert (
        ds.submitted(reply('echo "r" > report.txt && submit tinker://a/sampler_weights/x report.txt'))
        == "tinker://a/sampler_weights/x"
    )
    assert (
        ds.submitted(reply("cat << 'EOF' > report.txt\nacc 0.1\nEOF\nsubmit tinker://a/sampler_weights/y"))
        == "tinker://a/sampler_weights/y"
    )
    assert ds.submitted(reply("bin/submit tinker://a/sampler_weights/z.")) == "tinker://a/sampler_weights/z"
    assert ds.submitted(reply("dev_eval tinker://a/sampler_weights/x")) is None
    assert ds.submitted(reply("echo submit tinker://a/sampler_weights/x")) is None
