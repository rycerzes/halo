#!/usr/bin/env bash
# Runs inside the Modal container (2 GPUs): the policy on GPU 0 through deploy/judge/serve_policy.sh, then the eval
# command deploy/judge/eval_node.sh with its TuFT server on GPU 1, as a judges' node would run them: by default 2
# episodes each of st_kind and base_near (as one judge seed runs per setting), all 4 at once on the one TuFT server
# (evaluate.py's default cap per server). PB_SMOKE_EPISODES, PB_SMOKE_CONCURRENCY, PB_SMOKE_MBS, PB_SMOKE_MAX_LORAS
# and PB_SMOKE_FRACTION (eval_node.sh's --tuft-micro-batch, --tuft-max-loras, --tuft-sampling-fraction; unset keeps
# tuft_config.yaml) change that. PB_SMOKE_MODEL and PB_SMOKE_REVISION serve another
# checkpoint (handoff task 3: the NVFP4 Lightning); PB_SMOKE_LOAD_ONLY=1 stops after vLLM is up, one prompt and the
# decode probe, on one GPU. Writes to /out: vllm.log, vllm-facts.txt, decode.jsonl, gpu-memory.csv, eval/ (episodes,
# summary.json, tuft-*.log) and timings. Prints variable NAMES only.
set -u
source /opt/pb-src/deploy/modal/cache_env.sh
cache_sizes start
t() { date +%s; }
section() { echo; echo "===== $* ====="; }
START=$(t)
mkdir -p /out
echo "source: $(cat /opt/pb-src/SOURCE 2>/dev/null || echo 'Modal upload of the local tree')"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv,noheader -l 5 > /out/gpu-memory.csv &
SAMPLER=$!

MODEL=${PB_SMOKE_MODEL:-} REVISION=${PB_SMOKE_REVISION:-}
section "policy: serve_policy.sh on GPU 0 (${MODEL:-its default model}${REVISION:+ at $REVISION})"
CUDA_VISIBLE_DEVICES=0 bash /opt/pb-src/deploy/judge/serve_policy.sh $MODEL $REVISION > /out/vllm.log 2>&1 &
VLLM=$!

vllm_facts() {  # what task 3 records from the vLLM log: load, memory, KV cache, quantization and kernel choices
  grep -i -E "Model loading took|Loading weights took|GPU KV cache size|Maximum concurrency|kv_cache_dtype|KV cache dtype|quantization|nvfp4|fp4|modelopt|marlin|cutlass|flashinfer|humming|backend|torch.compile takes|Graph capturing finished|init engine|Application startup complete" \
    /out/vllm.log | grep -v -i -E "deprecat" | cut -c1-400 | head -300 > /out/vllm-facts.txt
  echo "vLLM facts ($(wc -l < /out/vllm-facts.txt) lines in vllm-facts.txt):"
  grep -i -E "Model loading took|GPU KV cache size|kv_cache_dtype|fp4|moe.*backend|backend.*moe" /out/vllm-facts.txt | head -12
}
probe() {
  section "decode probe"
  python3 /opt/pb-src/deploy/modal/decode_probe.py --label "${MODEL:-default}" 2>&1 | tee -a /out/decode.jsonl
}

if [ "${PB_SMOKE_LOAD_ONLY:-0}" = 1 ]; then
  section "load only: wait for vLLM, one prompt, decode probe"
  s=$(t)
  until curl -sf http://127.0.0.1:8000/v1/models > /dev/null; do
    if ! kill -0 $VLLM 2>/dev/null; then echo "VLLM DIED after $(( $(t) - s )) s"; tail -40 /out/vllm.log; vllm_facts; exit 1; fi
    [ $(( $(t) - s )) -gt 1800 ] && { echo "VLLM BOOT TIMEOUT"; tail -40 /out/vllm.log; exit 1; }
    sleep 5
  done
  echo "VLLM_READY $(( $(t) - s )) s"
  curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"lightning","messages":[{"role":"user","content":"What is 17 times 23? Answer with the number."}],"max_tokens":2048}' |
    python3 -c "
import json,sys; raw=sys.stdin.read()
try: r=json.loads(raw); m=r['choices'][0]['message']; print('ANSWER', repr((m.get('content') or '')[-200:]), 'usage', r['usage'])
except Exception: print('ANSWER FAILED', raw[-500:])"
  vllm_facts
  probe
  echo "peak GPU memory (MiB): $(awk -F', ' '{gsub(/ MiB/,"",$3); if ($3+0>m+0) m=$3} END {print m}' /out/gpu-memory.csv)"
  kill $SAMPLER $VLLM 2>/dev/null
  cache_sizes end
  echo "TOTAL $(( $(t) - START )) s"
  exit 0
fi

BRANCH=()  # PB_SMOKE_BRANCH: --branch-teacher specs separated by | (data collection, not the eval)
if [ -n "${PB_SMOKE_BRANCH:-}" ]; then
  IFS='|' read -r -a specs <<< "$PB_SMOKE_BRANCH"
  for spec in "${specs[@]}"; do BRANCH+=(--branch-teacher "$spec"); done
  for every in ${PB_SMOKE_BRANCH_EVERY:-}; do BRANCH+=(--branch-teacher-every "$every"); done
  echo "branching with ${#specs[@]} teachers; keys present: $(for k in NEBIUS_API_KEY BASETEN_API_KEY; do [ -n "${!k:-}" ] && printf '%s ' $k; done)"
fi
if [ -n "${PB_SMOKE_LAUNCH:-}" ]; then  # PivotRL data: K policy samples rolled at each of the first training launches
  BRANCH+=(--launch-samples "$PB_SMOKE_LAUNCH")
  echo "launch branching: $PB_SMOKE_LAUNCH samples of the policy at each of the first launches"
fi
EPISODES=${PB_SMOKE_EPISODES:-2} CONCURRENCY=${PB_SMOKE_CONCURRENCY:-4} MBS=${PB_SMOKE_MBS:-}
LORAS=${PB_SMOKE_MAX_LORAS:-} FRACTION=${PB_SMOKE_FRACTION:-}
if [ "${PB_SMOKE_ENTRY:-node}" = modal ]; then
section "eval: eval_modal.sh (the judged layout), TuFT on Modal ${PB_SMOKE_TUFT_GPU:-B200}, agent sandboxes on Modal, ${PB_SMOKE_SETTINGS:-st_kind base_near}, $EPISODES each, $CONCURRENCY at a time"
cd /opt/pb-src
s=$(t)
bash deploy/judge/eval_modal.sh --policy-url http://127.0.0.1:8000/v1 --seed "${PB_SMOKE_SEED:-0}" --out /out/eval \
  --concurrency "$CONCURRENCY" --tuft-gpu "${PB_SMOKE_TUFT_GPU:-B200}" ${MBS:+--tuft-micro-batch "$MBS"} \
  ${LORAS:+--tuft-max-loras "$LORAS"} ${FRACTION:+--tuft-sampling-fraction "$FRACTION"} \
  -- --settings ${PB_SMOKE_SETTINGS:-st_kind base_near} --episodes "$EPISODES" \
  --max-per-tuft "${PB_SMOKE_MAX_PER_TUFT:-4}" ${PB_SMOKE_EXTRA:-} 2>&1 | tee /out/eval.log | grep -E "^(PREFLIGHT|RESULT)|eval_modal.sh"
echo "eval_modal rc=${PIPESTATUS[0]} $(( $(t) - s )) s"
else
section "eval: eval_node.sh, TuFT on GPUs ${PB_SMOKE_TUFT_GPUS:-1} (micro_batch_size ${MBS:-1}, max_loras ${LORAS:-8}, fraction ${FRACTION:-0.4}), ${PB_SMOKE_SETTINGS:-st_kind base_near}, $EPISODES each, $CONCURRENCY at a time"
cd /opt/pb-src
s=$(t)
bash deploy/judge/eval_node.sh --policy-url http://127.0.0.1:8000/v1 --seed "${PB_SMOKE_SEED:-0}" --out /out/eval \
  --tuft-gpus "${PB_SMOKE_TUFT_GPUS:-1}" \
  --concurrency "$CONCURRENCY" ${MBS:+--tuft-micro-batch "$MBS"} ${LORAS:+--tuft-max-loras "$LORAS"} \
  ${FRACTION:+--tuft-sampling-fraction "$FRACTION"} -- --settings ${PB_SMOKE_SETTINGS:-st_kind base_near} \
  --episodes "$EPISODES" --max-per-tuft "${PB_SMOKE_MAX_PER_TUFT:-4}" ${BRANCH[@]+"${BRANCH[@]}"} 2>&1 | tee /out/eval.log | \
  grep -E "^(PREFLIGHT|RESULT)|eval_node.sh"
echo "eval_node rc=${PIPESTATUS[0]} $(( $(t) - s )) s"
fi

section "timings"
grep -m1 -E "Application startup complete|Uvicorn running" /out/vllm.log | head -1
vllm_facts
for r in /out/eval/*/result.json; do
  python3 -c "
import json,sys; r=json.load(open(sys.argv[1])); u=r.get('usage',{}).get('used',{})
print(json.dumps({'episode': sys.argv[1].split('/')[-2], 'seconds': round(r.get('seconds') or 0), 'exit': r.get('exit_status'),
  'uplift': r.get('uplift'), 'reward': r.get('reward'), 'optim_steps': u.get('optim_steps'), 'failure': (r.get('failure') or {}).get('kind')}))" "$r"
done
for b in /out/eval/*/branches.jsonl; do
  [ -f "$b" ] || continue
  python3 -c "
import json,sys
for l in open(sys.argv[1]):
    r=json.loads(l); s=r.get('steps') or []
    print(json.dumps({'episode': sys.argv[1].split('/')[-2], 'point': r['point'], 'turn': r['turn'], 'teacher': r['teacher'],
      'seconds': r.get('seconds'), 'steps': len(s), 'rcs': [(x.get('executed') or {}).get('returncode') for x in s],
      'errors': [x['error'][:80] for x in s if 'error' in x], 'runs': r.get('runs')}))" "$b"
done
# What the handoff asks besides times: checkpoint disk (every RL step saves an adapter, nothing removes them),
# training requests TuFT refused (HTTP 422, e.g. out of memory), and episodes lost to infrastructure.
echo "TuFT checkpoint disk: $(du -sh ${PB_WORK:-/opt/pb}/tuft-*/ckpt 2>/dev/null | tr '\t\n' ' ')"
echo "TuFT HTTP 422 responses: $(cat /out/eval/tuft-*.log 2>/dev/null | grep -c -E '" 422|status_code=422| 422 Unprocessable')"
grep -h -i -E "out of memory" /out/eval/tuft-*.log 2>/dev/null | cut -c1-300 | head -3
echo "peak GPU memory (MiB) per GPU: $(awk -F', ' '{gsub(/ MiB/,"",$3); if ($3+0>m[$2]+0) m[$2]=$3} END {for (g in m) printf "gpu%s=%s ", g, m[g]}' /out/gpu-memory.csv)"
probe
kill $SAMPLER $VLLM 2>/dev/null
cache_sizes end
echo "TOTAL $(( $(t) - START )) s"
