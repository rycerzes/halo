#!/usr/bin/env bash
# Retrain the submitted model from base Nemotron 3.5 Lightning: two LoRA SFT stages on one GPU, in Halo's training
# image (1.3.0). Run from the repository root:
#
#   bash examples/sft/nemotron_h/retrain-posttrain-agent.sh
#
# Stage 1 (proc2-sft1): ...-proc2.yaml from the base model, 2 epochs, 190 steps; its final merged save is
#   checkpoint-190.
# Stage 2 (proc3c-sft1): ...-proc3c.yaml, a new LoRA on stage 1's checkpoint-190, 1 epoch, 39 steps; its merged save
#   checkpoint-39 is the submitted model (rycerzes/halo-nemotron-3.5-lightning-posttrain-agent).
# Both recipes run unchanged except output_dir; seed is the trainer default (42). Each save is a merged 63 GB
# checkpoint (stage 1 keeps 3, stage 2 one): about 260 GB of disk under OUT. Measured on 1x H200 (HF Jobs, image
# public.ecr.aws/whitecircle/halo:hopper-1.3.0): 3,294 s and 782 s of training.
#
# Env: OUT (default /tmp/halo-retrain, outside the repo), CUDA_VISIBLE_DEVICES (default 0; the recipes are EP1 on one
#   GPU, and more processes would change the global batch), EXTRA (more --key=value overrides for both stages, for a
#   smoke test only).
# Data: rycerzes/halo-lightning-agent-procedure, configs proc2 and proc3c. Halo loads the Hub's current files and the
#   base model's main, so the script first checks both are the ones these runs trained on and stops if not.
set -euo pipefail
OUT=${OUT:-/tmp/halo-retrain}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
HERE=$(cd "$(dirname "$0")" && pwd)
DATASET=rycerzes/halo-lightning-agent-procedure
mkdir -p "$OUT"

python3 - "$DATASET" <<'EOF'
import sys
from huggingface_hub import HfApi
expected = {  # LFS sha256, or the git blob id of a small file
    "proc2/train.jsonl": "fede6846dde8b61a14a6d97eb08c85edc632114b3aca696a651ae4c17d261729",
    "proc2/test.jsonl": "cd9193698a9f855133fe4deb0ab5f616eccfbdf2",
    "proc3c/train.jsonl": "71c28f46e2634b2791fa2e849b9bc6b963ce2169e5556a36c0be6f003302169e",
    "proc3c/test.jsonl": "751a88f3c6e60fdfd3c477ebdf6edb8b4a2ca3ad",
}
found = {f.path: (f.lfs.sha256 if f.lfs else f.blob_id)
         for f in HfApi().get_paths_info(sys.argv[1], list(expected), repo_type="dataset", expand=True)}
bad = [p for p in expected if found.get(p) != expected[p]]
if bad:
    sys.exit(f"{sys.argv[1]}: files differ from the training run's: {bad}")
print(f"{sys.argv[1]}: proc2 and proc3c files match the training run")
base, rev = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"
head = HfApi().model_info(base).sha
if head != rev:
    sys.exit(f"{base}: the Hub's main is {head}; stage 1 trained from {rev}")
print(f"{base}: main is {rev}, as in the training run")
EOF

stage() {  # stage <name> <recipe> [more halo overrides]
  local name=$1 recipe=$2
  shift 2
  mkdir -p "$OUT/$name"
  sed "s#^output_dir: .*#output_dir: $OUT/$name/ckpt#" "$HERE/$recipe" > "$OUT/$name/config.yaml"
  echo "== $name: $recipe -> $OUT/$name/ckpt"
  local t0
  t0=$(date +%s)
  # shellcheck disable=SC2086  # EXTRA is a list of overrides
  halo launch sft "$OUT/$name/config.yaml" "$@" --report_to=none ${EXTRA:-} 2>&1 | tee "$OUT/$name/train.log"
  echo "== $name: training took $(( $(date +%s) - t0 )) s"
}

stage proc2-sft1 nemotron-3.5-lightning-ep1-lora-posttrain-agent-proc2.yaml
STAGE1=$(ls -d "$OUT"/proc2-sft1/ckpt/checkpoint-* | sort -V | tail -1)
echo "== stage 1 final save: $STAGE1 (the submitted run's was checkpoint-190)"

stage proc3c-sft1 nemotron-3.5-lightning-ep1-lora-posttrain-agent-proc3c.yaml --model_name_or_path="$STAGE1"
FINAL=$(ls -d "$OUT"/proc3c-sft1/ckpt/checkpoint-* | sort -V | tail -1)
echo "== final model: $FINAL (the submitted run's was checkpoint-39); serve it with"
echo "   bash packages/posttrain-broker/deploy/judge/serve_policy.sh $FINAL"
