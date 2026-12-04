# Entry script of the Azure Container Apps benchmark job. Installs TuFT into its own venv at start (the published
# TuFT image keeps its venv under /root and Container Apps runs it as a non-root user). Reads from the environment:
#   TUFT_CONFIG_B64  base64 TuFT config      TUFT_API_KEY  key listed in its authorized_users
#   PKG_B64          base64 tar.gz of packages/posttrain-broker
#   BENCH_ARGS       arguments for the benchmark runs, ';'-separated (one run per entry)
#   BASE_MODEL       the model the server loads and the benchmark uses
#   TRACKIO_PROJECT, TRACKIO_BUCKET, HF_TOKEN   where the runs are logged (optional)
set -euo pipefail
TUFT_VERSION=${TUFT_VERSION:-0.2.2}
# Resolve every dependency as of this date, so a release made later cannot change the install
# (opentelemetry-sdk 1.46.0, released 2026-12-04 17:20 UTC, breaks TuFT 0.2.2's import).
export UV_EXCLUDE_NEWER=${UV_EXCLUDE_NEWER:-2026-12-04T00:00:00Z}
VENV=/tmp/tuft-venv
PY=$VENV/bin/python
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || echo "nvidia-smi not in image"
started=$(date +%s)
python3 -m pip install --quiet --user uv
UV="$(python3 -m site --user-base)/bin/uv"
"$UV" venv --quiet --python 3.12 "$VENV"
"$UV" pip install --quiet --python "$PY" "tuft==$TUFT_VERSION"
echo "BENCH {\"kind\": \"install\", \"seconds\": $(( $(date +%s) - started ))}"
echo "$TUFT_CONFIG_B64" | base64 -d > /tmp/tuft_config.yaml
mkdir -p /tmp/ckpt /tmp/pkg
started=$(date +%s)
$PY -m tuft launch --host 127.0.0.1 --port 10610 --config /tmp/tuft_config.yaml --checkpoint-dir /tmp/ckpt \
  > /tmp/tuft.log 2>&1 &
server=$!
until curl -sf http://127.0.0.1:10610/api/v1/healthz > /dev/null; do
  if ! kill -0 "$server" 2> /dev/null; then tail -n 80 /tmp/tuft.log; exit 1; fi
  if (( $(date +%s) - started > 1200 )); then echo "server not healthy after 20 min"; tail -n 80 /tmp/tuft.log; exit 1; fi
  sleep 5
done
echo "BENCH {\"kind\": \"server_ready\", \"seconds\": $(( $(date +%s) - started ))}"
echo "$PKG_B64" | base64 -d | tar -xz -C /tmp/pkg
# Keep TuFT's own pins while adding the task libraries and trackio.
"$UV" pip freeze --python "$PY" | grep -E '^(torch|vllm|transformers|tinker|numpy|huggingface-hub)==' > /tmp/pins.txt
"$UV" pip install --quiet --python "$PY" -c /tmp/pins.txt "/tmp/pkg[inner,episode]"
track=()
if [[ -n "${TRACKIO_PROJECT:-}" ]]; then track=(--trackio-project "$TRACKIO_PROJECT" --trackio-bucket "$TRACKIO_BUCKET"); fi
IFS=';' read -ra runs <<< "$BENCH_ARGS"
for args in "${runs[@]}"; do
  if [[ "$args" == episode* ]]; then
    # An episode against this server, without a sandbox (Container Apps can't run bwrap): `episode <run.py args>`.
    out=/tmp/episodes/$(date +%s%N)
    mkdir -p /tmp/episodes
    # shellcheck disable=SC2086
    MSWEA_SILENT_STARTUP=1 $PY -m posttrain_broker.episode.run ${args#episode} --local --out "$out" \
      --base-model "$BASE_MODEL" --tuft-url http://127.0.0.1:10610 --sandbox-python "$PY" \
      || { echo "EPISODE_FAILED"; tail -n 40 /tmp/tuft.log; continue; }
    $PY -c "import json,sys; [print('TRAJ', json.dumps({'role': m['role'], 'content': str(m.get('content'))[-600:]})) for m in json.load(open(sys.argv[1]))['messages'][2:]]" "$out/trajectory.json"
    continue
  fi
  # shellcheck disable=SC2086
  $PY -m posttrain_broker.bench $args --base-model "$BASE_MODEL" --api-key "$TUFT_API_KEY" "${track[@]}" || { tail -n 80 /tmp/tuft.log; exit 1; }
done
echo "BENCH {\"kind\": \"done\", \"seconds\": $(( $(date +%s) - started ))}"
