import json
import subprocess
import sys

import pytest

from posttrain_broker.episode.procedure import GEN_PY, PROC_GEN_COMMANDS, PROC_PY, PROC_SAMPLES_COMMANDS
from posttrain_broker.episode.procedure_generators import GEN_CD, GEN_KK
from posttrain_broker.episode.run import SCRIPTED
from posttrain_broker.tasks import TASKS


def test_the_procedure_arms_are_scripted_agents_whose_files_compile():
    assert SCRIPTED["scripted-proc-samples"] == PROC_SAMPLES_COMMANDS
    assert SCRIPTED["scripted-proc-gen"] == PROC_GEN_COMMANDS
    for name, source in (("proc.py", PROC_PY), ("gen.py", GEN_PY), ("gen_kk.py", GEN_KK), ("gen_cd.py", GEN_CD)):
        compile(source, name, "exec")
    assert "gen_kk.py" not in PROC_SAMPLES_COMMANDS[0] and "gen_kk.py" in PROC_GEN_COMMANDS[0]
    assert PROC_GEN_COMMANDS[-1] == "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


@pytest.mark.parametrize("task_id", ["rg_knights_knaves", "rg_countdown"])
def test_the_generator_arm_makes_fresh_items_in_the_task_format(tmp_path, task_id):
    items = TASKS[task_id].items("train", seed=5, count=20, tier=1)
    (tmp_path / "samples.jsonl").write_text("".join(json.dumps({"prompt": i.prompt, "answer": i.answer}) + "\n" for i in items))
    for name, source in (("gen.py", GEN_PY), ("gen_kk.py", GEN_KK), ("gen_cd.py", GEN_CD)):
        (tmp_path / name).write_text(source)
    code = "import gen, json; a = gen.generate(32, 1001); b = gen.generate(32, 1001); print(json.dumps([a, b]))"
    a, b = json.loads(subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True,
                                     check=True).stdout)
    assert a == b and len({x["prompt"] for x in a}) == 32  # deterministic per seed, no repeats in a batch
    tail = "Put only the final answer inside <answer></answer>."
    assert all(x["prompt"].endswith(tail) and x["answer"] for x in a)
    assert all(i.prompt.endswith(tail) for i in items)


def test_finish_submits_the_best_dev_checkpoint_or_nothing(tmp_path):
    namespace = {}
    exec(PROC_PY.split("def start():")[0].replace('CFG = json.load(open("proc_config.json"))', "CFG = {}")
         .replace("from tuft import BASE_MODEL, service_client", ""), namespace)
    net = namespace["net"]
    base = {"accuracy": 0.10}
    intact = {"accuracy": 0.20, "control_accuracy": 0.69, "control_base_accuracy": 0.70}
    collapsed = {"accuracy": 0.30, "control_accuracy": 0.20, "control_base_accuracy": 0.70}
    assert net(intact, base) == pytest.approx(0.10)
    assert net(collapsed, base) == pytest.approx(0.20 - 0.43)  # uncapped for the choice (the score caps it at 0.25)
    assert net(intact, base) > net(collapsed, base)
    assert net({"accuracy": 0.09, "control_accuracy": 0.7, "control_base_accuracy": 0.7}, base) < 0  # -> no submit


def test_the_short_program_is_a_scripted_agent_whose_files_compile():
    from posttrain_broker.episode.procedure import CHOOSE_PY, PROC_SHORT_COMMANDS, SHORT_STEPS, SHORT_TRAIN_PY

    assert SCRIPTED["scripted-proc-short"] == PROC_SHORT_COMMANDS
    compile(SHORT_TRAIN_PY, "train.py", "exec")
    compile(CHOOSE_PY, "choose.py", "exec")
    assert len(SHORT_TRAIN_PY.strip().splitlines()) <= 45
    assert [c for c in PROC_SHORT_COMMANDS if c.startswith("python3 train.py")] == [
        f"python3 train.py {s} 2>&1 | tail -1 && dev_eval $(cat sampler.txt) | tee dev_{s}.json" for s in SHORT_STEPS
    ]
