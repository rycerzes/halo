#!/usr/bin/env bash
# General-capability check on HF Jobs, inside the judges' vLLM image (public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0),
# one H200: serve each model with serve_policy.sh's flags (plus tool calling) and run general_check.py against it.
# Env: RUN_NAME, ARMS (space-separated, in order: "base", an Azure folder such as proc2-sft1/checkpoint-190, or
#   "blend:ALPHA", base + ALPHA * (TUNED_AZ - base) built in the job with blend.py; an arm may end in "@area,area" to
#   run only those areas), TUNED_AZ (the Azure folder blends start from), BLEND_B64 (blend.py),
#   AZ_CONTAINER_URL, GC_B64 (general_check.py), LIMIT (items per area, 0 = all), AREAS (default all four),
#   MAX_TOKENS (reply cap, default 32768: the pilot cut 2 of 80 thinking replies at 16384).
# Secrets: AZ_SAS (container SAS with read, write and list; no leading ?), HF_TOKEN (optional).
# Results go to $AZ_CONTAINER_URL/general-check/$RUN_NAME/<arm>/ every 5 minutes and at the end of each arm.
set -u
W=/tmp/gc
mkdir -p "$W/out"
echo "$GC_B64" | base64 -d > "$W/general_check.py"
{ date -u +%FT%TZ; nvidia-smi; df -h /tmp; } > "$W/out/env.txt" 2>&1
curl -sL https://aka.ms/downloadazcopy-v10-linux | tar xz -C /tmp && AZ=$(ls /tmp/azcopy_linux_amd64_*/azcopy | head -1)
DEST="$AZ_CONTAINER_URL/general-check/$RUN_NAME"
sync_out() { "$AZ" copy "$W/out/*" "$DEST/?$AZ_SAS" --recursive --overwrite=true --log-level=ERROR > /dev/null 2>&1; }

# The runner's own venv, so vLLM's environment is left as the judges have it.
curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL=/tmp/uvbin sh > /dev/null 2>&1
# bfcl-eval holds numpy below 2, which pyarrow 24 (wanted by datasets 5.2) cannot import; pyarrow 19 reads the same
# files, so it is swapped in after the resolve (the environment the scorers were checked in).
/tmp/uvbin/uv venv -q -p 3.12 "$W/venv" && /tmp/uvbin/uv pip install -q -p "$W/venv/bin/python" \
  openai==3.66.0 datasets==5.2.0 "lm-eval[ifeval]==0.4.13" bfcl-eval==2026.3.23 soundfile==0.14.0 \
  > "$W/out/pip.log" 2>&1 && /tmp/uvbin/uv pip install -q -p "$W/venv/bin/python" pyarrow==19.0.1 >> "$W/out/pip.log" 2>&1 \
  && "$W/venv/bin/python" -I -c "import datasets, pyarrow, numpy, bfcl_eval, lm_eval; print(datasets.__version__, pyarrow.__version__, numpy.__version__)" >> "$W/out/pip.log" 2>&1
echo "runner venv exit $?" | tee -a "$W/out/exit.txt"

# PROCEXEC_AZ: an Azure path to the procedure-execution check's states.jsonl, for arms that run area procexec.
if [ -n "${PROCEXEC_AZ:-}" ]; then
  "$AZ" copy "$AZ_CONTAINER_URL/$PROCEXEC_AZ?$AZ_SAS" "$W/procexec_states.jsonl" --log-level=ERROR > /dev/null 2>&1
  export PROCEXEC_STATES="$W/procexec_states.jsonl"
  echo "procexec states: $(wc -l < "$PROCEXEC_STATES")" | tee -a "$W/out/exit.txt"
fi

( while sleep 300; do sync_out; done ) &
syncer=$!

BASE_ID=nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
BASE_REV=a9904d24bcc1d289a1950fa9d2b978c47cf903b9
for SPEC in $ARMS; do
  ARM=${SPEC%%@*}
  ARM_AREAS=${AREAS:-ifeval mmlu_pro gsm8k bfcl}
  [ "$SPEC" != "$ARM" ] && ARM_AREAS=${SPEC#*@} && ARM_AREAS=${ARM_AREAS//,/ }
  name=${ARM//\//_}; name=${name//:/_}
  mkdir -p "$W/out/$name"
  t0=$(date +%s)
  if [ "$ARM" = base ]; then
    MODEL=$BASE_ID
    REV=(--revision $BASE_REV)
  elif [ "${ARM%%:*}" = blend ]; then
    if [ ! -d /tmp/tuned ]; then
      mkdir -p /tmp/tuned
      "$AZ" copy "$AZ_CONTAINER_URL/$TUNED_AZ/*?$AZ_SAS" /tmp/tuned/ --recursive --log-level=WARNING > "$W/out/$name/azcopy.log" 2>&1
      echo "$TUNED_AZ download exit $? files $(find /tmp/tuned -type f | wc -l)" | tee -a "$W/out/exit.txt"
    fi
    BASE_DIR=$(python3 -c "from huggingface_hub import snapshot_download as s; print(s('$BASE_ID', revision='$BASE_REV'))")
    echo "$BLEND_B64" | base64 -d > "$W/blend.py"
    MODEL=/tmp/blend
    rm -rf "$MODEL"
    python3 "$W/blend.py" "$BASE_DIR" /tmp/tuned "$MODEL" "${ARM#blend:}" > "$W/out/$name/blend.log" 2>&1
    echo "$ARM blend exit $? seconds $(( $(date +%s) - t0 )): $(tail -n 1 "$W/out/$name/blend.log")" | tee -a "$W/out/exit.txt"
    REV=()
  else
    MODEL=/tmp/model
    rm -rf "$MODEL" && mkdir -p "$MODEL"
    "$AZ" copy "$AZ_CONTAINER_URL/$ARM/*?$AZ_SAS" "$MODEL/" --recursive --log-level=WARNING > "$W/out/$name/azcopy.log" 2>&1
    echo "$ARM download exit $? seconds $(( $(date +%s) - t0 )) files $(find "$MODEL" -type f | wc -l)" | tee -a "$W/out/exit.txt"
    REV=()
  fi
  VLLM_SERVER_DEV_MODE=0 vllm serve "$MODEL" "${REV[@]}" --served-model-name lightning --host 127.0.0.1 --port 8000 \
    --trust-remote-code --mamba-ssm-cache-dtype float32 --reasoning-parser nemotron_v3 \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder --max-model-len 65536 > "$W/out/$name/vllm.log" 2>&1 &
  vpid=$!
  for _ in $(seq 1 180); do curl -sf http://127.0.0.1:8000/v1/models > /dev/null && break; sleep 10; done
  echo "$ARM server up after $(( $(date +%s) - t0 )) s" | tee -a "$W/out/exit.txt"
  s0=$(date +%s)
  "$W/venv/bin/python" -I "$W/general_check.py" run --base-url http://127.0.0.1:8000/v1 --model lightning \
    --out "$W/out/$name" --limit "${LIMIT:-0}" --max-tokens "${MAX_TOKENS:-32768}" --areas $ARM_AREAS 2>&1 \
    | grep --line-buffered -v -i -E 'warn|nltk' | tee "$W/out/$name/run.log" | tail -n 40
  echo "$ARM run seconds $(( $(date +%s) - s0 ))" | tee -a "$W/out/exit.txt"
  kill $vpid; wait $vpid 2>/dev/null
  rm -rf /tmp/model /tmp/blend
  sync_out
done

# Every non-base arm against base, on the items both answered. BASE_PRIOR (an Azure folder of an earlier run's base
# arm) fills in areas this run's base arm skipped.
if [ -n "${BASE_PRIOR:-}" ]; then
  mkdir -p "$W/prior" && "$AZ" copy "$AZ_CONTAINER_URL/$BASE_PRIOR/*?$AZ_SAS" "$W/prior/" --recursive --log-level=ERROR > /dev/null 2>&1
  for f in "$W"/prior/*.jsonl; do [ -e "$W/out/base/$(basename "$f")" ] || cp "$f" "$W/out/base/"; done
fi
for SPEC in $ARMS; do
  ARM=${SPEC%%@*}; [ "$ARM" = base ] && continue
  name=${ARM//\//_}; name=${name//:/_}
  echo "== $ARM vs base"
  "$W/venv/bin/python" -I "$W/general_check.py" compare "$W/out/base" "$W/out/$name" 2>/dev/null | tee "$W/out/compare-$name.json"
done
kill $syncer 2>/dev/null
sync_out
cat "$W/out/exit.txt"
