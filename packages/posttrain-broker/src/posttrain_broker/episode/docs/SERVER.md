# This episode's training server

You train through the official `tinker` Python SDK (version 0.25.0). Its API reference is in `docs/tinker_api/`
(copied from github.com/thinking-machines-lab/tinker at that version, Apache-2.0, see `docs/tinker_api/LICENSE`),
and its source is installed: `python3 -c "import tinker; print(tinker.__file__)"`. `hello_tinker.py` shows every
call a training script needs on a toy example. This page says what differs here from Tinker's hosted service.

## What is where

- The server is TuFT, a self-hosted implementation of the Tinker API, reached through a local proxy that meters
  your budget. `from tuft import service_client, BASE_MODEL` gives a connected client. There is no internet.
- Only `BASE_MODEL` can be trained or sampled, with LoRA rank up to 32.
- `dev_eval`, `submit` and `budget` are **shell commands** (in `bin/`, on your PATH), not functions in the
  `tinker` package. Pass them a `tinker://.../sampler_weights/...` path from `save_weights_for_sampler`.

## Losses

`forward_backward(data, loss_fn=...)` accepts these losses here. Each datum carries `model_input` and
`loss_fn_inputs`; the server computes the target log-probs itself.

| `loss_fn` | `loss_fn_inputs` (one value per target position) | `loss_fn_config` |
|---|---|---|
| `cross_entropy` | `target_tokens`, `weights` | - |
| `importance_sampling` | `target_tokens`, `logprobs` (the sampler's), `advantages` | - |
| `ppo`, `cispo` | `target_tokens`, `logprobs`, `advantages` | `clip_low_threshold` (0.9), `clip_high_threshold` (1.1) |
| `dro` | `target_tokens`, `logprobs`, `advantages` | `beta` (0.01) |

Positions with weight 0 (or advantage 0) add nothing, so put zeros on the prompt.

## Budget and limits

- Metered: optimizer steps (`optim_step`), sampled sequences (`sample` with `num_samples`), and new training runs
  (`create_lora_training_client`). Resuming a saved run (`load_state`, `load_state_with_optimizer`) is not a new
  run. `budget` prints what is left, and every command's output ends with a `[left]` line.
- Every shell command has a time limit and background processes end with the command, so save state
  (`save_state`) as you go and resume in the next command.
- Not available: listing or downloading runs and checkpoints, other models, other episodes' checkpoints.

## Things that differ from the hosted service

- `save_weights_and_get_sampling_client(name=...)` ignores `name` and keeps nothing: use it to sample during
  training, but use `save_weights_for_sampler(name=...)` to get a path you can evaluate or submit.
- Futures: most calls return a future; `.result()` waits for it.

## How you are scored

The grader renders each hidden item with the tokenizer's chat template exactly as `render()` in `hello_tinker.py`
does (one user turn, generation prompt on, thinking off), decodes greedily from your submitted sampler weights, and
checks the answer inside the last `<answer></answer>`. TASK.md gives the rest.
