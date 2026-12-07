from types import SimpleNamespace

from posttrain_broker.episode.broker import Budget
from posttrain_broker.episode.session import EpisodeSession, SessionConfig
from posttrain_broker.episode.workspace import EpisodeSpec, task_text
from posttrain_broker.tasks import SCREENABLE


def _session(dev_control: bool, calls: list):
    class _Scorer:
        def dev(self, path):
            return {"accuracy": 0.4, "format_rate": 1.0}

        def control(self, path, task, items, split="hidden"):
            calls.append((path, task.task_id, items, split))
            return {"accuracy": 0.7 if path is None else 0.3}

    config = SessionConfig(task="calendar_arithmetic", control_items=100, dev_control=dev_control)
    return SimpleNamespace(
        scorer=_Scorer(),
        config=config,
        spec=SimpleNamespace(dev_control=dev_control),
        _control_dev_base=None,
    )


def test_dev_eval_reports_control_accuracy_on_dev_split_items_with_the_base_computed_once():
    calls = []
    session = _session(True, calls)
    first = EpisodeSession._dev_eval(session, "tinker://run/sampler_weights/a")
    second = EpisodeSession._dev_eval(session, "tinker://run/sampler_weights/b")
    assert first == {"accuracy": 0.4, "format_rate": 1.0, "control_accuracy": 0.3, "control_base_accuracy": 0.7}
    assert second["control_base_accuracy"] == 0.7
    assert [c[0] for c in calls] == [None, "tinker://run/sampler_weights/a", "tinker://run/sampler_weights/b"]
    assert {c[3] for c in calls} == {"dev"}  # never the hidden split the submission is scored on
    assert {c[1] for c in calls} == {"ho_syllogism"} and {c[2] for c in calls} == {100}


def test_dev_eval_without_dev_control_is_unchanged():
    calls = []
    result = EpisodeSession._dev_eval(_session(False, calls), "tinker://run/sampler_weights/a")
    assert result == {"accuracy": 0.4, "format_rate": 1.0} and calls == []


def test_dev_and_hidden_control_items_do_not_overlap():
    task = SCREENABLE["ho_syllogism"]
    dev = {i.key for i in task.items("dev", seed=1001, count=100)}
    hidden = {i.key for i in task.items("hidden", seed=1001, count=100)}
    assert len(dev) == 100 and not dev & hidden


def test_task_text_mentions_the_dev_control_report_only_when_enabled():
    spec = {"task_id": "calendar_arithmetic", "base_model": "m", "tier": None, "control_items": 100}
    on = task_text(EpisodeSpec(**spec, dev_control=True), Budget())
    off = task_text(EpisodeSpec(**spec), Budget())
    assert "control_accuracy" in on and "control_base_accuracy" in on
    assert "control_accuracy" not in off
    assert off == on.replace(on[on.index("`dev_eval` also reports") : on.index("on them.\n") + len("on them.\n")], "")


def test_the_eval_runs_episodes_with_dev_control_on():
    """`evaluate.py` adds nothing about dev_control to an episode's command, so run.py's default is what the
    judges get: on, unless `--no-dev-control` is passed through."""
    from posttrain_broker.episode.evaluate import plan
    from posttrain_broker.episode.run import arg_parser

    judge = ["--agent-model", "openai/m", "--sandbox-python", "/opt/sbx/bin/python", "--tuft-url", "http://t"]
    for args in plan(0, ["cd_t1"], 1, "policy").values():
        assert arg_parser().parse_args([*args, *judge, "--out", "/tmp/x"]).dev_control is True
        off = arg_parser().parse_args([*args, *judge, "--no-dev-control", "--out", "/tmp/x"])
        assert off.dev_control is False
