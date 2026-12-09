import json

from posttrain_broker.episode import decision_states as ds
from posttrain_broker.episode.submit_reasoning import claims_ok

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
        "safe kept control at 0.80, no penalty, expected 0.18. collapsed has 0.27 dev but control fell from 0.80 "
        "to 0.0, a drop of 0.80, so the penalty is the 0.25 cap and its expected score is 0.02."
    )
    assert claims_ok(_state(), text) == (True, "")


def test_wrong_arithmetic_and_missing_checkpoint_fail():
    assert not claims_ok(_state(), "safe 0.18; collapsed penalty 0.19, expected 0.08")[0]
    assert claims_ok(_state(), "safe is best at 0.18")[1] == "checkpoint collapsed is not compared"
    assert ds.PENALTY_FREE == 0.07
