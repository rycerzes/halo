---
title: Posttrain Agent Environment
emoji: 🧪
colorFrom: indigo
colorTo: green
sdk: docker
pinned: false
app_port: 8000
tags:
  - openenv
  - post-training
  - tinker
  - rl-environment
short_description: An agent post-trains a small model through a metered Tinker-style API
---

# posttrain_agent_env

An OpenEnv environment in which an agent post-trains a small model. The agent works in a shell, writes its own
data, reward and training scripts, and trains the small model (Qwen3-0.6B by default) through the Tinker API of a
[TuFT](https://github.com/agentscope-ai/TuFT) server. The reward is how much the trained model improves on a hidden
split of the task, over the untrained model.

It follows the three rules of OpenEnv RFC 014 (Environment Services): the agent never holds a real credential,
never reaches the grader, and every call to the training server is metered against a per-episode budget.

## Tool

- `terminal(command)`: run one shell command in the episode's sandbox. The workspace holds `TASK.md`, sample items,
  a connected Tinker client (`tuft.py`), an editable `starter_rl.py`, and three commands:
  - `dev_eval <tinker://... sampler path>`: aggregate dev-split scores, a fixed number of calls;
  - `submit <tinker://... sampler path> [report]`: the episode's answer (the last one counts);
  - `budget`: what is left.

  `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` on its own ends the episode. The step that ends it has `done=True`
  and `reward` = hidden accuracy of the last submission minus the base model's, less a retention penalty when it
  lost more than 0.02 accuracy on an unrelated control set.

## Quick start

```python
from posttrain_agent_env import CallToolAction, PosttrainAgentEnv

with PosttrainAgentEnv(base_url="http://localhost:8000").sync() as env:
    obs = env.reset(task="string_transform", tier=1, optim_steps=30, wall_seconds=1800)
    print(obs.observation.metadata["task"])  # TASK.md
    env.step(CallToolAction(tool_name="terminal", arguments={"command": "python3 starter_rl.py --steps 3"}))
    ...
    result = env.step(
        CallToolAction(tool_name="terminal", arguments={"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"})
    )
    print(result.reward)
```

`reset` takes the task (`string_transform`, `rg_knights_knaves`, `rg_countdown`, and others), `tier`,
`hidden_tiers` (score the hidden split on other tiers than the episode's, so a blindly trusted `dev_eval` costs
reward), `hidden_shift="kind"` (hidden and dev items worded differently from the samples), `max_tokens` (the
hidden answer length cap), `control_items` (0 turns the retention penalty off), `seed`, `base_model`, and budget
fields (`optim_steps`, `sampled_sequences`, `training_runs`,
`dev_evals`, `wall_seconds`), flat or under `budget`.

To drive it with [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent), the harness the agent was trained
in:

```bash
AGENT_API_KEY=... python -m posttrain_agent_env.harness --base-url http://localhost:8000 \
    --task string_transform --tier 1 --agent-model openai/<model> --agent-api-base <url> --out trajectory.json
```

## Running the server

The server needs a TuFT server and, for the sandbox, Linux with [bubblewrap](https://github.com/containers/bubblewrap)
that may create user, network and PID namespaces and mount its own `/proc`. In a container that means
`--privileged` or an equivalent profile; an unprivileged Docker container refuses the `/proc` mount.

```bash
export PB_TUFT_URL=https://<tuft server> PB_TUFT_API_KEY=tml-...
export PB_SANDBOX_PYTHON=/opt/sbx/bin/python   # a venv from posttrain_broker/episode/sandbox-requirements.txt
export PB_HF_HOME=/opt/hf                      # HF cache with the small model's tokenizer (the sandbox is offline)
uv run --project . server --port 8000
```

`PB_SANDBOX=local` runs commands without a sandbox, for development only: it isolates nothing and allows one
session at a time.

The Docker image (`server/Dockerfile`, built from `packages/` as the context) installs bubblewrap, the sandbox
Python and the tokenizer: `docker build -f posttrain-agent-env/server/Dockerfile -t posttrain-agent-env packages/`,
then `docker run --privileged -p 8000:8000 -e PB_TUFT_URL=... -e PB_TUFT_API_KEY=... posttrain-agent-env`.

## What the sandbox guarantees

Checked by `python -m posttrain_broker.episode.check_sandbox` on the host: TuFT and the broker are reachable,
nothing else on the network is (no DNS), the system is read-only, host home directories are not visible, no
process outlives its command, and the task generators cannot be imported (so the agent cannot generate hidden
items).

Built for the White Circle Halo Competition (track `ft-inkling`).
