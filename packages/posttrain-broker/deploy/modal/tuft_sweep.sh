#!/usr/bin/env bash
# Runs inside the Modal container (1 GPU): TuFT alone, with the eval's config (deploy/judge/tuft_config.yaml) plus
# micro_batch_size, for each value in PB_SWEEP_MBS (default "1 16"); under each, load_probe.py's TuFT-only load at each
# worker count in PB_SWEEP_WORKERS (default "4 8"), every worker 3 starter-shaped RL steps and a scoring pass. GPU
# memory is sampled every second per run into /out. Prints variable NAMES only, never values.
set -u
source /opt/pb-src/deploy/modal/cache_env.sh
t() { date +%s; }
section() { echo; echo "===== $* ====="; }
START=$(t)
mkdir -p /out
echo "source: $(cat /opt/pb-src/SOURCE 2>/dev/null || echo 'Modal upload of the local tree')"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
CLEAN=(env -u PYTHONPATH -u UV_OVERRIDE -u UV_INDEX_STRATEGY -u UV_BREAK_SYSTEM_PACKAGES -u UV_COMPILE_BYTECODE
  UV_EXCLUDE_NEWER=2026-12-04T00:00:00Z)

section "installs"
s=$(t)
python3 -m pip install -q --no-cache-dir --root-user-action=ignore 'uv==0.13.13'
"${CLEAN[@]}" uv venv -q --python "$(command -v python3)" /opt/tuft
"${CLEAN[@]}" uv pip install -q --python /opt/tuft/bin/python 'tuft==0.2.2'
"${CLEAN[@]}" uv venv -q --python "$(command -v python3)" /opt/probe
"${CLEAN[@]}" uv pip install -q --python /opt/probe/bin/python 'tinker>=0.25,<0.26' numpy httpx transformers jinja2
echo "installs: $(( $(t) - s )) s"

KEY="tml-$(python3 -c 'import secrets; print(secrets.token_urlsafe(18))')"
for mbs in ${PB_SWEEP_MBS:-1 16}; do
  section "micro_batch_size $mbs"
  dir=/opt/tuft-mbs$mbs
  mkdir -p "$dir/ckpt"
  sed -e "s#@CKPT@#$dir/ckpt#" -e "s#@KEY@#$KEY#" -e "s#@MODEL@#Qwen/Qwen3-0.6B#g" /opt/pb-src/deploy/judge/tuft_config.yaml |
    awk -v mbs="$mbs" '{print} /^    max_loras:/ {print "    micro_batch_size: " mbs}' > "$dir/config.yaml"
  grep -E "max_loras|micro_batch_size|sampling_memory_fraction" "$dir/config.yaml"
  s=$(t)
  HF_HOME=/cache/hf "${CLEAN[@]}" /opt/tuft/bin/python -m tuft launch --host 127.0.0.1 --port 10610 \
    --config "$dir/config.yaml" --checkpoint-dir "$dir/ckpt" > "/out/tuft-mbs$mbs.log" 2>&1 &
  tuft=$!
  until curl -sf http://127.0.0.1:10610/api/v1/healthz >/dev/null; do
    if ! kill -0 $tuft 2>/dev/null; then echo "TUFT DIED"; tail -30 "/out/tuft-mbs$mbs.log"; exit 1; fi
    [ $(( $(t) - s )) -gt 900 ] && { echo "TUFT BOOT TIMEOUT"; exit 1; }
    sleep 5
  done
  echo "TUFT_READY $(( $(t) - s )) s; idle memory $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
  for w in ${PB_SWEEP_WORKERS:-4 8}; do
    mem="/out/gpu-mbs$mbs-w$w.csv"
    nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l 1 > "$mem" &
    sampler=$!
    s=$(t)
    TUFT_URL=http://127.0.0.1:10610 TUFT_KEY=$KEY "${CLEAN[@]}" /opt/probe/bin/python \
      /opt/pb-src/deploy/modal/load_probe.py --tuft-only --workers "$w" --rl-steps 3 --label "mbs$mbs-w$w" \
      2>&1 | grep -E '^\{' | tee -a /out/probe.jsonl | grep summary
    kill $sampler 2>/dev/null
    echo "mbs $mbs, $w workers: $(( $(t) - s )) s; peak GPU memory $(awk -F', ' '{gsub(/ MiB/,"",$2); if ($2>m) m=$2} END {print m}' "$mem") MiB, peak utilization $(awk -F', ' '{gsub(/ %/,"",$3); if ($3>m) m=$3} END {print m}' "$mem") %"
  done
  kill $tuft 2>/dev/null; wait $tuft 2>/dev/null
  grep -i -E "out of memory|Traceback|unsupported LoRA" "/out/tuft-mbs$mbs.log" | tail -5
done
echo "TOTAL $(( $(t) - START )) s"
