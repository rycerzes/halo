#!/usr/bin/env bash
# The vLLM launch line for the policy, run in the public Halo vLLM image (vllm-0.32.0-1.3.0) on one GPU:
#   bash deploy/judge/serve_policy.sh [model or local path] [revision]
# Defaults to base Nemotron 3.5 Lightning at the revision our runs used; the trained model is passed as its Hub ID and
# revision. TP 1 fits Lightning on one B200 (measurements/serve-check.md in the notes repo). Halo's flags for the
# family come from agent-docs/models/nemotron-h.md. The eval reaches it at http://<host>:8000/v1 as `lightning`.
set -euo pipefail
MODEL=${1:-nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16}
REVISION=${2:-a9904d24bcc1d289a1950fa9d2b978c47cf903b9}
export VLLM_SERVER_DEV_MODE=0
# A local checkpoint (a path) has no revision.
case $MODEL in /*) REV=() ;; *) REV=(--revision "$REVISION") ;; esac
exec vllm serve "$MODEL" "${REV[@]}" --served-model-name lightning --host 0.0.0.0 --port 8000 \
  --trust-remote-code --mamba-ssm-cache-dtype float32 --reasoning-parser nemotron_v3 --tool-call-parser qwen3_coder \
  --max-model-len 65536
