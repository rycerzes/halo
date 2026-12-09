#!/usr/bin/env bash
# The eval command in the judged layout (DECISIONS 9 in the notes repo): score one policy model, for one judge seed,
# with TuFT and the agent's sandbox on Modal under the Modal credentials in the environment. Runs as any user in a
# container with default flags (no root, no bwrap, no /proc mount, no GPU needed for TuFT), from
# packages/posttrain-broker; the policy is served separately (serve_policy.sh) and reached by URL:
#   MODAL_TOKEN_ID=... MODAL_TOKEN_SECRET=... bash deploy/judge/eval_modal.sh --policy-url http://<vllm>:8000/v1 \
#       --seed 0 --out /tmp/eval-seed0 [--served-name lightning] [--concurrency N] [--tuft-servers N]
#       [--tuft-gpu B200] [--tuft-micro-batch N] [--tuft-max-loras N] [--tuft-sampling-fraction F]
#       [--policy-wait SECONDS] [--dry-run] [-- evaluate.py args]
# It installs uv and the broker's venv (packages resolved as of PIN_DATE, modal pinned) under $PB_WORK (default
# ~/.cache/pb-eval), waits for the policy to answer (--policy-wait, default 1800 s), and runs evaluate.py with
# --sandbox modal: evaluate.py starts the TuFT servers on Modal (default: enough for 4 episodes each, B200, the
# sweep's config), runs its preflight (Modal credentials, policy, TuFT, Hub), the episodes, and terminates the
# servers. Its RESULT line is the last line printed. Without --policy-url, pass the agent yourself after --
# (e.g. -- --agent-model scripted-starter). --dry-run prints the plan and starts nothing.
set -euo pipefail
PIN_DATE=2026-12-04T00:00:00Z
UV_VERSION=0.13.13
MODAL_VERSION=1.6.2
PKG=$(cd "$(dirname "$0")/../.." && pwd)
WORK=${PB_WORK:-$HOME/.cache/pb-eval}
SANDBOX_PYTHON=/opt/pb/sbx/bin/python  # inside the agent's Modal Sandbox (remote.py's image)
SANDBOX_HF=/opt/pb/hf
policy_url="" served_name=lightning seed="" out="" concurrency=4 policy_wait=1800 dry_run=0 extra=() tuft=()
while [ $# -gt 0 ]; do
  case $1 in
    --policy-url) policy_url=$2; shift 2 ;;
    --served-name) served_name=$2; shift 2 ;;
    --seed) seed=$2; shift 2 ;;
    --out) out=$2; shift 2 ;;
    --concurrency) concurrency=$2; shift 2 ;;
    --policy-wait) policy_wait=$2; shift 2 ;;
    --tuft-servers | --tuft-gpu | --tuft-micro-batch | --tuft-max-loras | --tuft-sampling-fraction | --tuft-timeout)
      tuft+=("$1" "$2"); shift 2 ;;
    --dry-run) dry_run=1; shift ;;
    --) shift; extra=("$@"); break ;;
    *) echo "eval_modal.sh: unknown argument $1" >&2; exit 64 ;;
  esac
done
[ -n "$seed" ] && [ -n "$out" ] || { echo "eval_modal.sh: --seed and --out are required" >&2; exit 64; }
agent=()
if [ -n "$policy_url" ]; then
  agent=(--agent-model "openai/$served_name" --agent-api-base "$policy_url")
elif [[ " ${extra[*]-} " != *" --agent-model "* ]]; then
  echo "eval_modal.sh: --policy-url is required (or an --agent-model after --)" >&2
  exit 64
fi
evaluate=(python -m posttrain_broker.episode.evaluate --seed "$seed" --out "$out" --concurrency "$concurrency"
  --tuft-on modal ${tuft[@]+"${tuft[@]}"} ${agent[@]+"${agent[@]}"} --sandbox modal
  --sandbox-python "$SANDBOX_PYTHON" --hf-home "$SANDBOX_HF" ${extra[@]+"${extra[@]}"})

if [ "$dry_run" = 1 ]; then
  echo "work dir: $WORK (uv $UV_VERSION, broker venv with modal $MODAL_VERSION, packages as of $PIN_DATE)"
  echo "policy: ${policy_url:-none (agent given after --)}; TuFT and the agent's sandbox on Modal"
  keys=MISSING; [ -n "${MODAL_TOKEN_ID:-}" ] && [ -n "${MODAL_TOKEN_SECRET:-}" ] && keys=set
  echo "Modal credentials: $keys"
  echo "evaluate: ${evaluate[*]}"
  exit 0
fi
[ -n "${MODAL_TOKEN_ID:-}" ] && [ -n "${MODAL_TOKEN_SECRET:-}" ] || {
  echo "eval_modal.sh: set MODAL_TOKEN_ID and MODAL_TOKEN_SECRET (the workspace that runs TuFT and the sandboxes)" >&2
  exit 65
}

# The image's variables serve its own vLLM: PYTHONPATH loads Halo's vLLM patches and UV_OVERRIDE pins its versions.
# Neither may reach the broker's venv.
clean=(env -u PYTHONPATH -u UV_OVERRIDE -u UV_INDEX_STRATEGY -u UV_BREAK_SYSTEM_PACKAGES -u UV_COMPILE_BYTECODE
  UV_EXCLUDE_NEWER="$PIN_DATE")
mkdir -p "$WORK" "$out"
[ -x "$WORK/uv/bin/uv" ] || {
  python3 -m venv "$WORK/uv"
  "$WORK/uv/bin/python" -m pip install -q --no-cache-dir "uv==$UV_VERSION"
}
uv="$WORK/uv/bin/uv"
# The package needs Python 3.12 or newer: the image's python3 is 3.12; elsewhere uv finds or downloads one.
"${clean[@]}" "$uv" venv -q --allow-existing --python '>=3.12' "$WORK/broker"
"${clean[@]}" "$uv" pip install -q --python "$WORK/broker/bin/python" "$PKG[episode]" "modal==$MODAL_VERSION"

if [ -n "$policy_url" ]; then
  waited=0
  until curl -sf "${policy_url%/}/models" >/dev/null; do
    if [ "$waited" -ge "$policy_wait" ]; then
      echo "eval_modal.sh: the policy at $policy_url did not answer in $policy_wait s" >&2
      break
    fi
    sleep 10; waited=$((waited + 10))
  done
fi

cd "$WORK"
# The agent's litellm sends no request without a key, even to a vLLM that checks none. Unless the caller passes the
# server's key in AGENT_API_KEY, give it a random one: the episode blanks every key's value from its outputs, so a
# common word such as EMPTY would be blanked from trajectories too.
agent_key=${AGENT_API_KEY:-"local-$(python3 -c 'import secrets; print(secrets.token_hex(16))')"}
AGENT_API_KEY=$agent_key HF_HOME="$WORK/hf" MSWEA_SILENT_STARTUP=1 \
  "${clean[@]}" "$WORK/broker/bin/${evaluate[0]}" -W ignore "${evaluate[@]:1}"
