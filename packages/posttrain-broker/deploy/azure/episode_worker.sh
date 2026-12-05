# Entry script of an episode worker (Azure Container Apps job replica, CPU only, no sandbox).
# Installs the broker and a sandbox Python once, then claims episode specs from a queue on the mounted Azure Files
# share until none is left. A spec is one line of `posttrain_broker.episode.run` arguments in
# /mnt/out/queues/$QUEUE/<id>.args; claiming is an atomic mkdir of /mnt/out/claims/<id>. Each episode runs on local
# disk (its Unix sockets can't live on SMB) and its result, trajectory and the agent's files go to
# /mnt/out/results/<id>/. Reads from the environment:
#   PKG_B64         base64 tar.gz of packages/posttrain-broker
#   QUEUE           queue folder name           TUFT_URL, TUFT_API_KEY   the TuFT server for this worker
#   AGENT_API_KEY   the agent model's key
set -euo pipefail
export UV_EXCLUDE_NEWER=${UV_EXCLUDE_NEWER:-2026-12-05T00:00:00Z}
OUT=/mnt/out
python3 -m pip install --quiet --user uv
UV="$(python3 -m site --user-base)/bin/uv"
mkdir -p /tmp/pkg && echo "$PKG_B64" | base64 -d | tar -xz -C /tmp/pkg
"$UV" venv --quiet --python 3.12 /tmp/host
"$UV" pip install --quiet --python /tmp/host/bin/python "/tmp/pkg[episode]"
"$UV" venv --quiet --python 3.12 /tmp/sbx
"$UV" pip install --quiet --python /tmp/sbx/bin/python -r /tmp/pkg/src/posttrain_broker/episode/sandbox-requirements.txt
HF_HOME=/tmp/hf /tmp/sbx/bin/python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B')"
echo "WORKER ready on $(hostname)"
mkdir -p "$OUT/claims" "$OUT/results"
while true; do
  claimed=""
  for spec in "$OUT/queues/$QUEUE"/*.args; do
    [ -e "$spec" ] || break
    id=$(basename "$spec" .args)
    if mkdir "$OUT/claims/$id" 2> /dev/null; then claimed=$id; break; fi
  done
  [ -n "$claimed" ] || { echo "WORKER queue $QUEUE empty"; exit 0; }
  args=$(cat "$OUT/queues/$QUEUE/$claimed.args")
  local_out=/tmp/ep/$claimed
  dest="$OUT/results/$claimed"
  mkdir -p "$dest"
  echo "EPISODE_START $claimed $args"
  # shellcheck disable=SC2086
  if HF_HOME=/tmp/hf MSWEA_SILENT_STARTUP=1 /tmp/host/bin/python -W ignore -m posttrain_broker.episode.run $args \
      --local --out "$local_out" --tuft-url "$TUFT_URL" --sandbox-python /tmp/sbx/bin/python --hf-home /tmp/hf \
      > "/tmp/$claimed.log" 2>&1; then
    status=done
  else
    status=failed
  fi
  tail -n 60 "/tmp/$claimed.log" > "$dest/log_tail.txt"
  for f in result.json trajectory.json; do [ -f "$local_out/$f" ] && cp "$local_out/$f" "$dest/"; done
  if [ -d "$local_out/workspace" ]; then
    mkdir -p "$dest/workspace"
    find "$local_out/workspace" -maxdepth 1 -type f \( -name '*.py' -o -name '*.md' -o -name '*.txt' \) -size -2M \
      -exec cp {} "$dest/workspace/" \;
  fi
  echo "$status" > "$dest/status"
  echo "EPISODE_END $claimed $status"
  rm -rf "$local_out"
done
