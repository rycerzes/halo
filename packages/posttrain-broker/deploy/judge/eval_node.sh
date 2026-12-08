#!/usr/bin/env bash
# The eval command: score one policy model, for one judge seed, on this node. Run as root in the public Halo vLLM image
# with the GPUs, --init and SYS_ADMIN (or --privileged), from packages/posttrain-broker; the policy is served
# separately (serve_policy.sh) and reached by URL:
#   bash deploy/judge/eval_node.sh --policy-url http://<vllm>:8000/v1 --seed 0 --out /tmp/eval-seed0 \
#       [--served-name lightning] [--tuft-gpus "1 2 3 4 5 6 7"] [--concurrency N] [--policy-wait SECONDS]
#       [--tuft-micro-batch N] [--tuft-max-loras N] [--tuft-sampling-fraction F] [--dry-run] [-- evaluate.py args]
# It installs the pinned bubblewrap and three venvs (packages resolved as of PIN_DATE), starts one TuFT server per GPU
# in --tuft-gpus (default: every visible GPU but 0, or GPU 0 alone on a one-GPU node), waits for them, and runs
# evaluate.py against all of them, one episode per server at a time by default, once the policy answers (it may still
# be loading: --policy-wait, default 1800 s). --tuft-micro-batch sets TuFT's micro_batch_size (TuFT's default is 1:
# one forward and backward pass per datum, run one after another); --tuft-max-loras and --tuft-sampling-fraction replace
# tuft_config.yaml's max_loras (8) and sampling_memory_fraction (vLLM's share of the GPU, 0.4). The B200 sweep's pick is
# 8, 16 and 0.2 (measurements/tuft-b200-sweep.md in the notes repo). evaluate.py's preflight runs first;
# its RESULT line is the last line printed. --dry-run prints the plan and starts nothing.
set -euo pipefail
PIN_DATE=2026-12-04T00:00:00Z
UV_VERSION=0.13.13
TUFT_VERSION=0.2.2
BASE_MODEL=Qwen/Qwen3-0.6B
PKG=$(cd "$(dirname "$0")/../.." && pwd)
WORK=${PB_WORK:-/opt/pb}
policy_url="" served_name=lightning seed="" out="" tuft_gpus="" concurrency="" policy_wait=1800 dry_run=0 extra=()
micro_batch="" max_loras="" fraction=""
while [ $# -gt 0 ]; do
  case $1 in
    --policy-url) policy_url=$2; shift 2 ;;
    --served-name) served_name=$2; shift 2 ;;
    --seed) seed=$2; shift 2 ;;
    --out) out=$2; shift 2 ;;
    --tuft-gpus) tuft_gpus=$2; shift 2 ;;
    --concurrency) concurrency=$2; shift 2 ;;
    --policy-wait) policy_wait=$2; shift 2 ;;
    --tuft-micro-batch) micro_batch=$2; shift 2 ;;
    --tuft-max-loras) max_loras=$2; shift 2 ;;
    --tuft-sampling-fraction) fraction=$2; shift 2 ;;
    --dry-run) dry_run=1; shift ;;
    --) shift; extra=("$@"); break ;;
    *) echo "eval_node.sh: unknown argument $1" >&2; exit 64 ;;
  esac
done
[ -n "$policy_url" ] && [ -n "$seed" ] && [ -n "$out" ] || {
  echo "eval_node.sh: --policy-url, --seed and --out are required" >&2
  exit 64
}
if [ -z "$tuft_gpus" ]; then
  count=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l | tr -d ' ')
  [ "$count" -ge 1 ] || { echo "eval_node.sh: no GPU visible; pass --tuft-gpus" >&2; exit 65; }
  if [ "$count" -eq 1 ]; then tuft_gpus=0; else tuft_gpus=$(seq -s ' ' 1 $((count - 1))); fi
fi
read -r -a gpus <<< "$tuft_gpus"
urls=()
for i in "${!gpus[@]}"; do urls+=("http://127.0.0.1:$((10610 + i))"); done
concurrency=${concurrency:-${#gpus[@]}}
evaluate=(python -m posttrain_broker.episode.evaluate --seed "$seed" --out "$out" --concurrency "$concurrency"
  --tuft-url "${urls[@]}" --agent-model "openai/$served_name" --agent-api-base "$policy_url"
  --sandbox-python "$WORK/sbx/bin/python" --hf-home "$WORK/hf" ${extra[@]+"${extra[@]}"})

if [ "$dry_run" = 1 ]; then
  echo "TuFT servers: ${#gpus[@]} (GPUs ${gpus[*]}) at ${urls[*]}"
  echo "TuFT config: micro_batch_size ${micro_batch:-1 (TuFT default)}, max_loras ${max_loras:-8}," \
    "sampling_memory_fraction ${fraction:-0.4}"
  echo "evaluate: ${evaluate[*]}"
  exit 0
fi

# The image's variables serve its own vLLM: PYTHONPATH loads Halo's vLLM patches and UV_OVERRIDE pins its versions.
# Neither may reach TuFT's torch and vLLM, or the broker's and sandbox's venvs.
# Teacher keys (data collection with --branch-teacher only) reach the episodes, not TuFT or the installs.
clean=(env -u PYTHONPATH -u UV_OVERRIDE -u UV_INDEX_STRATEGY -u UV_BREAK_SYSTEM_PACKAGES -u UV_COMPILE_BYTECODE
  -u NEBIUS_API_KEY -u BASETEN_API_KEY UV_EXCLUDE_NEWER="$PIN_DATE")
mkdir -p "$WORK" "$out"
bash "$PKG/deploy/judge/install_bubblewrap.sh"
python3 -m pip install -q --no-cache-dir --root-user-action=ignore "uv==$UV_VERSION"
"${clean[@]}" uv venv -q --python "$(command -v python3)" "$WORK/tuft"
"${clean[@]}" uv pip install -q --python "$WORK/tuft/bin/python" "tuft==$TUFT_VERSION" &
tuft_install=$!
"${clean[@]}" uv venv -q --python "$(command -v python3)" "$WORK/broker"
"${clean[@]}" uv pip install -q --python "$WORK/broker/bin/python" "$PKG[episode]"
"${clean[@]}" uv venv -q --python "$(command -v python3)" "$WORK/sbx"
"${clean[@]}" uv pip install -q --python "$WORK/sbx/bin/python" -r "$PKG/src/posttrain_broker/episode/sandbox-requirements.txt"
HF_HOME="$WORK/hf" "$WORK/sbx/bin/python" -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('$BASE_MODEL')" >/dev/null
wait "$tuft_install"

key="tml-$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')"
pids=()
trap 'kill ${pids[@]+"${pids[@]}"} 2>/dev/null || true' EXIT
for i in "${!gpus[@]}"; do
  dir="$WORK/tuft-$i"
  mkdir -p "$dir/ckpt"
  sed -e "s#@CKPT@#$dir/ckpt#" -e "s#@KEY@#$key#" -e "s#@MODEL@#$BASE_MODEL#g" \
    ${max_loras:+-e "s#^    max_loras: .*#    max_loras: $max_loras#"} \
    ${fraction:+-e "s#^    sampling_memory_fraction: .*#    sampling_memory_fraction: $fraction#"} \
    "$PKG/deploy/judge/tuft_config.yaml" |
    awk -v mbs="$micro_batch" '{print} mbs != "" && /^    max_loras:/ {print "    micro_batch_size: " mbs}' > "$dir/config.yaml"
  CUDA_VISIBLE_DEVICES=${gpus[$i]} HF_HOME="$WORK/hf" "${clean[@]}" "$WORK/tuft/bin/python" -m tuft launch \
    --host 127.0.0.1 --port $((10610 + i)) --config "$dir/config.yaml" --checkpoint-dir "$dir/ckpt" \
    > "$out/tuft-$i.log" 2>&1 &
  pids+=($!)
done
for url in "${urls[@]}"; do
  for _ in $(seq 180); do curl -sf "$url/api/v1/healthz" >/dev/null && break; sleep 5; done
done

waited=0
until curl -sf "${policy_url%/}/models" >/dev/null; do
  [ "$waited" -ge "$policy_wait" ] && { echo "eval_node.sh: the policy at $policy_url did not answer in $policy_wait s" >&2; break; }
  sleep 10; waited=$((waited + 10))
done

cd /tmp
# The agent's litellm sends no request without a key, even to a vLLM that checks none. Unless the caller passes the
# server's key in AGENT_API_KEY, give it a random one: the episode blanks every key's value from its outputs, so a
# common word such as EMPTY would be blanked from trajectories too.
agent_key=${AGENT_API_KEY:-"local-$(python3 -c 'import secrets; print(secrets.token_hex(16))')"}
AGENT_API_KEY=$agent_key TUFT_API_KEY=$key HF_HOME="$WORK/hf" MSWEA_SILENT_STARTUP=1 \
  "$WORK/broker/bin/${evaluate[0]}" -W ignore "${evaluate[@]:1}"
