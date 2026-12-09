import json

from posttrain_broker.episode import decision_states as ds
from posttrain_broker.episode.submit_reasoning import claims_ok, invented_name, names

FENCE = "```mswea_bash_command"


def report(acc, ctl):
    return json.dumps({"split": "dev", "accuracy": acc, "control_accuracy": ctl, "control_base_accuracy": 0.8})


def _state():
    prompt = [
        {"role": "system", "content": "system", "reasoning_content": ""},
        {"role": "user", "content": "task", "reasoning_content": ""},
        {
            "role": "assistant",
            "content": f"x\n{FENCE}\ndev_eval tinker://a/sampler_weights/safe\n```",
            "reasoning_content": "",
        },
        {"role": "user", "content": report(0.18, 0.80), "reasoning_content": ""},
        {
            "role": "assistant",
            "content": f"x\n{FENCE}\ndev_eval tinker://b/sampler_weights/collapsed\n```",
            "reasoning_content": "",
        },
        {"role": "user", "content": report(0.27, 0.0), "reasoning_content": ""},
    ]
    evaluated = {
        "tinker://a/sampler_weights/safe": {"accuracy": 0.18, "control": 0.8, "control_base": 0.8},
        "tinker://b/sampler_weights/collapsed": {"accuracy": 0.27, "control": 0.0, "control_base": 0.8},
    }
    return {"prompt": prompt, "meta": {"evaluated": evaluated, "dev_base": 0.15}}


def test_correct_comparison_passes():
    text = (
        "safe beats collapsed by 0.16 in expected score; collapsed has 27% dev accuracy. "
        "safe kept control at 0.80, no penalty, expected 0.18. collapsed has 0.27 dev but control fell from 0.80 "
        "to 0.0, a drop of 0.80, so the penalty is the 0.25 cap and its expected score is 0.02."
    )
    assert claims_ok({**_state(), "action": "submit tinker://a/sampler_weights/safe"}, text) == (True, "")


def test_wrong_arithmetic_and_missing_checkpoint_fail():
    assert not claims_ok(_state(), "safe 0.18; collapsed penalty 0.19, expected 0.08")[0]
    state = {**_state(), "action": "submit tinker://a/sampler_weights/safe"}
    assert claims_ok(state, "the first run is best at 0.18")[1] == "chosen checkpoint safe is not named"
    assert not claims_ok(state, "safe: control 0.81 above 0.72, penalty 0.02")[0]
    assert ds.PENALTY_FREE == 0.07


def test_a_checkpoint_named_by_its_step_counts():
    assert names("Step 15 also reaches 0.21", "kk8_s15")
    assert names("Checkpoint 22 scores best", "cal_ckpt_22")
    assert not names("Step 10 scores best", "kk8_s15")


def test_an_invented_checkpoint_name_is_caught():
    shown = "dev_eval tinker://x/sampler_weights/calendar_run1 and tinker://y/sampler_weights/sft_step24"
    assert invented_name("I tried run2 and run3 earlier", shown) == "run2"
    assert invented_name("calendar_run1 and step-24 and Qwen3", shown + " Qwen3-0.6B") is None
