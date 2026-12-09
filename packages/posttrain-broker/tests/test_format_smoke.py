import json

from posttrain_broker.episode.format_smoke import measure, report, states


def test_measure_flags_what_gate_1_learned():
    clean = measure({"content": "Run.\n```mswea_bash_command\nls\n```", "reasoning": "abc", "finish_reason": "stop"})
    assert clean == {
        "no_single_action": False,
        "text_after_action": False,
        "thought_tag": False,
        "made_up_returncode": False,
        "tag_wrapper": False,
        "reasoning_chars": 3,
    }
    bad = measure(
        {
            "content": "<thought\nx\n```mswea_bash_command\nls\n```\n</thought\n> <returncode>0</returncode>",
            "finish_reason": "stop",
        }
    )
    assert bad["text_after_action"] and bad["thought_tag"] and bad["made_up_returncode"]
    assert measure({"content": "<r>\nx\n</r>\n```mswea_bash_command\nls\n```"})["tag_wrapper"]
    assert measure({"content": "no action"})["no_single_action"]


def test_states_and_report(tmp_path):
    episode = tmp_path / "eval-st_kind-policy-s1"
    episode.mkdir()
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "task"}]
    for i in range(6):
        messages += [
            {"role": "assistant", "content": f"a{i}"},
            {"role": "user", "content": f"<returncode>{1 if i == 2 else 0}</returncode>"},
        ]
    (episode / "trajectory.json").write_text(json.dumps({"info": {}, "messages": messages}))
    picked = states(episode)
    # a2 failed, so the next decision (turn 3) is after_failure; the middle (6 // 2 = 3) is the same turn, skipped
    assert [s["state"].split(":", 1)[1] for s in picked] == ["opening:0", "after_failure:3"]
    samples = tmp_path / "samples.jsonl"
    samples.write_text(
        json.dumps(
            {
                "state": picked[0]["state"],
                "replies": [{"content": "```mswea_bash_command\nls\n```", "reasoning": "xy"}],
            }
        )
        + "\n"
    )
    got = report(samples)
    assert got["replies"] == 1 and got["no_single_action"] == 0 and got["reasoning_median/opening"] == 2
