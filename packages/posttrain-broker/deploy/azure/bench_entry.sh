# Entry script of the Azure Container Apps benchmark job. Installs TuFT into its own venv at start (the published
# TuFT image keeps its venv under /root and Container Apps runs it as a non-root user). Reads from the environment:
#   TUFT_CONFIG_B64  base64 TuFT config      TUFT_API_KEY  key listed in its authorized_users
#   PKG_B64          base64 tar.gz of packages/posttrain-broker
#   BENCH_ARGS       arguments for the benchmark runs, ';'-separated (one run per entry)
set -euo pipefail
TUFT_VERSION=${TUFT_VERSION:-0.2.2}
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
# --no-deps: tinker and numpy stay at the versions TuFT pins.
"$UV" pip install --quiet --python "$PY" --no-deps /tmp/pkg
IFS=';' read -ra runs <<< "$BENCH_ARGS"
for args in "${runs[@]}"; do
  # shellcheck disable=SC2086
  $PY -m posttrain_broker.bench --api-key "$TUFT_API_KEY" $args || { tail -n 80 /tmp/tuft.log; exit 1; }
done
echo "BENCH {\"kind\": \"done\", \"seconds\": $(( $(date +%s) - started ))}"
