from posttrain_broker.episode import rft_set


def _result(uplift, control_base, control_final, submitted=True):
    return {
        "submissions": [{"sampler_path": "tinker://a/sampler_weights/x"}] if submitted else [],
        "uplift": uplift,
        "control_base": {"accuracy": control_base},
        "control_final": {"accuracy": control_final},
    }


def test_net_reward_is_the_eval_formula():
    assert rft_set.net_reward(_result(0.10, 0.80, 0.78)) == 0.10  # drop 0.02: inside the free 0.07
    assert abs(rft_set.net_reward(_result(0.14, 0.73, 0.27)) - (0.14 - 0.25)) < 1e-9  # penalty capped at 0.25
    assert abs(rft_set.net_reward(_result(0.10, 0.80, 0.70)) - (0.10 - 0.03)) < 1e-9
    assert rft_set.net_reward(_result(0.10, 0.80, 0.80, submitted=False)) == 0.0


def test_is_submit_reads_a_submit_line():
    assert rft_set.is_submit("```mswea_bash_command\nsubmit tinker://a/sampler_weights/x\n```")
    assert rft_set.is_submit("```mswea_bash_command\necho done > report.txt && submit tinker://a/x\n```")
    assert not rft_set.is_submit("```mswea_bash_command\ncat SERVER.md\n```")
