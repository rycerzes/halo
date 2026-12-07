#!/usr/bin/env bash
# Runs inside the Modal container (2 GPUs): the policy on GPU 0 through deploy/judge/serve_policy.sh, then the eval
# command deploy/judge/eval_node.sh with its TuFT server on GPU 1, as a judges' node would run them: by default 2
# episodes each of st_kind and base_near (as one judge seed runs per setting), all 4 at once on the one TuFT server
# (evaluate.py's default cap per server). PB_SMOKE_EPISODES, PB_SMOKE_CONCURRENCY and PB_SMOKE_MBS (TuFT's
# micro_batch_size; unset keeps TuFT's default of 1) change that. Writes to /out:
# vllm.log, gpu-memory.csv, eval/ (episodes, summary.json, tuft-*.log) and timings. Prints variable NAMES only.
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

section "policy: serve_policy.sh on GPU 0"
CUDA_VISIBLE_DEVICES=0 bash /opt/pb-src/deploy/judge/serve_policy.sh > /out/vllm.log 2>&1 &
VLLM=$!

EPISODES=${PB_SMOKE_EPISODES:-2} CONCURRENCY=${PB_SMOKE_CONCURRENCY:-4} MBS=${PB_SMOKE_MBS:-}
section "eval: eval_node.sh, TuFT on GPU 1 (micro_batch_size ${MBS:-1}), ${PB_SMOKE_SETTINGS:-st_kind base_near}, $EPISODES each, $CONCURRENCY at a time"
cd /opt/pb-src
s=$(t)
bash deploy/judge/eval_node.sh --policy-url http://127.0.0.1:8000/v1 --seed 0 --out /out/eval --tuft-gpus 1 \
  --concurrency "$CONCURRENCY" ${MBS:+--tuft-micro-batch "$MBS"} -- --settings ${PB_SMOKE_SETTINGS:-st_kind base_near} \
  --episodes "$EPISODES" 2>&1 | tee /out/eval.log | \
  grep -E "^(PREFLIGHT|RESULT)|eval_node.sh"
echo "eval_node rc=${PIPESTATUS[0]} $(( $(t) - s )) s"

section "timings"
grep -m1 -E "Application startup complete|Uvicorn running" /out/vllm.log | head -1
echo "vLLM log lines with load/compile times:"
grep -E "Loading weights took|Model loading took|torch.compile takes|Graph capturing finished|init engine" /out/vllm.log | tail -6
for r in /out/eval/*/result.json; do
  python3 -c "
import json,sys; r=json.load(open(sys.argv[1])); u=r.get('usage',{}).get('used',{})
print(json.dumps({'episode': sys.argv[1].split('/')[-2], 'seconds': round(r.get('seconds') or 0), 'exit': r.get('exit_status'),
  'uplift': r.get('uplift'), 'reward': r.get('reward'), 'optim_steps': u.get('optim_steps'), 'failure': (r.get('failure') or {}).get('kind')}))" "$r"
done
echo "peak GPU memory (MiB) per GPU: $(awk -F', ' '{gsub(/ MiB/,"",$3); if ($3>m[$2]) m[$2]=$3} END {for (g in m) printf "gpu%s=%s ", g, m[g]}' /out/gpu-memory.csv)"
kill $SAMPLER $VLLM 2>/dev/null
cache_sizes end
echo "TOTAL $(( $(t) - START )) s"
