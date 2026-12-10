#!/usr/bin/env bash
# Offline GRPO (or METHOD, e.g. dpo or sft) from a merged checkpoint on Azure (or, without MODEL_AZ, the recipe's model), inside public.ecr.aws/whitecircle/halo:hopper-1.3.0 on HF Jobs.
# Env: RUN_NAME, CFG_B64 (recipe), MODEL_AZ (the merged checkpoint's folder in the container, e.g.
#   dagger123v2-sft1/checkpoint-34), AZ_CONTAINER_URL (https://<acct>.blob.core.windows.net/<container>), EXTRA (more
#   `--key=value` overrides, e.g. "--max_steps=10 --save_strategy=no" for a smoke).
# Secrets: HF_TOKEN (the private dataset), AZ_SAS (container SAS with read, write and list; no leading ?).
# Writes each save's merged checkpoint (63 GB) to $AZ_CONTAINER_URL/$RUN_NAME/checkpoint-*, checked by file count and
# bytes; the run's log, trainer state and the job's exit lines to $AZ_CONTAINER_URL/$RUN_NAME/logs/.
set -u
OUT=/tmp/out
MODEL=/tmp/model
mkdir -p "$OUT" "$MODEL"
echo "$CFG_B64" | base64 -d > "$OUT/config.yaml"
sed -i "s#^output_dir: .*#output_dir: $OUT/ckpt#" "$OUT/config.yaml"
{ date -u +%FT%TZ; nvidia-smi; } > "$OUT/env.txt" 2>&1
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv -l 10 > "$OUT/gpu.csv" 2>&1 &
smi=$!
curl -sL https://aka.ms/downloadazcopy-v10-linux | tar xz -C /tmp && AZ=$(ls /tmp/azcopy_linux_amd64_*/azcopy | head -1)
t0=$(date +%s)
MODEL_ARG=()
if [ -n "${MODEL_AZ:-}" ]; then
  "$AZ" copy "$AZ_CONTAINER_URL/$MODEL_AZ/*?$AZ_SAS" "$MODEL/" --recursive --log-level=WARNING > "$OUT/azcopy_model.log" 2>&1
  echo "model download exit $? seconds $(( $(date +%s) - t0 )) files $(find "$MODEL" -type f | wc -l)" | tee "$OUT/exit.txt"
  MODEL_ARG=(--model_name_or_path="$MODEL")
else
  echo "no MODEL_AZ: the recipe's model_name_or_path" | tee "$OUT/exit.txt"
fi
start=$(date +%s)
# shellcheck disable=SC2086  # EXTRA is a list of overrides
halo launch "${METHOD:-grpo/offline}" "$OUT/config.yaml" "${MODEL_ARG[@]}" --report_to=none ${EXTRA:-} \
  > "$OUT/train.log" 2>&1
code=$?
echo "train exit $code seconds $(( $(date +%s) - start ))" >> "$OUT/exit.txt"
kill $smi 2>/dev/null
tail -n 25 "$OUT/train.log"
for c in $(ls -d "$OUT"/ckpt/checkpoint-* 2>/dev/null | sort -V); do
  u0=$(date +%s)
  "$AZ" copy "$c" "$AZ_CONTAINER_URL/$RUN_NAME/?$AZ_SAS" --recursive --log-level=WARNING > "$OUT/azcopy_$(basename "$c").log" 2>&1
  rc=$?
  local_n=$(find "$c" -type f | wc -l); local_b=$(find "$c" -type f -printf '%s\n' | awk '{s+=$1} END {print s}')
  remote=$("$AZ" list "$AZ_CONTAINER_URL/$RUN_NAME/$(basename "$c")?$AZ_SAS" --machine-readable 2>/dev/null \
    | awk -F'Content Length: ' 'NF>1 {n++; s+=$2} END {print n+0, s+0}')
  echo "azure $(basename "$c") exit $rc seconds $(( $(date +%s) - u0 )) local $local_n files $local_b bytes, remote $remote" >> "$OUT/exit.txt"
done
mkdir -p "$OUT/logs"
cp "$OUT/train.log" "$OUT/exit.txt" "$OUT/gpu.csv" "$OUT/config.yaml" "$OUT/logs/" 2>/dev/null
find "$OUT/ckpt" -name trainer_state.json -exec cp {} "$OUT/logs/" \; 2>/dev/null
sed -i -E 's/sig=[^&" ]*/sig=REDACTED/g' "$OUT"/azcopy_*.log
"$AZ" copy "$OUT/logs" "$AZ_CONTAINER_URL/$RUN_NAME/?$AZ_SAS" --recursive --log-level=WARNING > /dev/null 2>&1
grep -v -i "sas\|sig=" "$OUT/exit.txt"
echo "peak GPU memory (MiB): $(awk -F', ' 'NR>1 {gsub(/ MiB/,"",$2); if ($2+0>m+0) m=$2} END {print m}' "$OUT/gpu.csv")"
exit $code
