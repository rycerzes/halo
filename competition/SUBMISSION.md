# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, nebius, baseten, white-circle
- Team lead: @rycerzes
- Branch of the public fork that holds the final code: work

## What changed and why

We built an agent environment (`packages/posttrain-broker`) in which a model post-trains Qwen3-0.6B through a
Tinker-compatible API (TuFT) in 30 minutes, scored on a hidden split minus a capped control-set penalty, and trained
Nemotron 3.5 Lightning in it with Halo. Teacher SFT, DAgger, PivotRL, DPO and rejection-sampling SFT did not beat base
Lightning. What did: a fixed, measured training procedure given as a hint during collection, then LoRA SFT on
Lightning's own episodes with the hint stripped, and a short second LoRA on base Lightning's own correct tool calls to
repair the native tool use the first stage cost. The trained model stays within 2 points of base on IFEval,
MMLU-Pro, GSM8K and BFCL. Model: `rycerzes/halo-nemotron-3.5-lightning-posttrain-agent`; data:
`rycerzes/halo-lightning-agent-procedure`.
Writeup: https://huggingface.co/spaces/rycerzes/halo-nemotron-posttrain-agent (episode explorer: https://rycerzes-halo-nemotron-posttrain-agent.static.hf.space/episodes).

## Result

Mean episode reward (hidden-split uplift of Qwen3-0.6B minus a capped control-set penalty), base Lightning −0.022,
trained 0.080: +0.102, 95% CI [+0.067, +0.142], over 42 episodes per model paired by setting and episode seed (7
settings, two of them held-out task families, × seeds 9101-9106). Agent: mini-swe-agent 2.4.6, bash only;
temperature 1.0, top_p 0.95; models on vLLM 0.32.0 on 1× H200, TuFT on A100, episodes in bwrap. Per setting (base →
trained): kk_shift 0.006 → 0.122, kk_cap −0.113 → 0.122, cd_t1 0.029 → 0.160, cal_kind 0.001 → 0.008, st_kind −0.026
→ 0.024, base_near (held out) −0.065 → 0.002, rc_far (held out) 0.013 → 0.125. In the judged layout (Modal B200,
judge seed 8002) the stage-1 model, which plays like the submitted one, scored 0.076 against base 0.022.

## How to reproduce

```bash
# training (run.command): two LoRA SFT stages, from base Lightning, in the Halo 1.3.0 image
bash examples/sft/nemotron_h/retrain-posttrain-agent.sh
# eval (finetune.eval_command), after serving the model with deploy/judge/serve_policy.sh, with MODAL_TOKEN_ID/SECRET set
bash packages/posttrain-broker/deploy/judge/eval_modal.sh --policy-url http://localhost:8000/v1 --seed <seed> --out /tmp/eval-<seed>
```

Training: 1 GPU, measured on H200, 69 minutes. Eval: one GPU for vLLM on the node; TuFT and the agent's sandboxes run
on Modal under the judges' keys.

## What it builds on

Halo 1.3.0; TuFT 0.2.2 (agentscope-ai/TuFT); mini-swe-agent 2.4.6; the Tinker Python SDK 0.25 and its API
reference; Qwen/Qwen3-0.6B; reasoning-gym 0.1.25 and Reasoning Core 0.5.0 (every task item); vLLM 0.32.0; trackio;
bubblewrap; Salesforce/xlam-function-calling-60k (CC-BY-4.0); bfcl-eval 2026.3.23; lm-eval
0.4.13 with google/IFEval, TIGER-Lab/MMLU-Pro and openai/gsm8k. Environment design after FrontierSWE's FrogsGame,
RE-Bench and PostTrainBench; DAgger, PivotRL and CaRT in the rounds that did not beat base. Partner platforms: Modal (the eval's TuFT servers and
sandboxes; collection and gates), Nebius Token Factory (Kimi-K3.1-Pro and base Lightning episodes), Baseten (Nemotron 3
Ultra labels in the DAgger rounds), White Circle (policy verdicts in the reward of the offline GRPO round, which is not
in the submitted model).

## Limits

One training seed, and 42-pair measurements rather than the judges' 3 seeds. The model runs one fixed procedure: on
the held-out families it closes 0.38 of the gap to Kimi-K3.1-Pro against 0.77 on the training families, and the
cal_kind and st_kind gains are not significant. The general check uses public proxies, not the judges' sets.
Training time on B200 is not measured.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @rycerzes, 2026-12-04
- Rules read and accepted by: @SourasishBasu (confirmed to the team lead; recorded on his behalf by @rycerzes, 2026-12-14)
