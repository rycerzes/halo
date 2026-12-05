# Entry script of the TuFT Container App: install TuFT into its own venv and serve it on 0.0.0.0:10610.
#   TUFT_CONFIG_B64  base64 TuFT config, with the service key in authorized_users
set -euo pipefail
TUFT_VERSION=${TUFT_VERSION:-0.2.2}
# Resolve every dependency as of this date (opentelemetry-sdk 1.46.0, released 2026-12-04 17:20 UTC, breaks TuFT
# 0.2.2's import).
export UV_EXCLUDE_NEWER=${UV_EXCLUDE_NEWER:-2026-12-04T00:00:00Z}
VENV=/tmp/tuft-venv
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || echo "nvidia-smi not in image"
python3 -m pip install --quiet --user uv
UV="$(python3 -m site --user-base)/bin/uv"
"$UV" venv --quiet --python 3.12 "$VENV"
"$UV" pip install --quiet --python "$VENV/bin/python" "tuft==$TUFT_VERSION"
echo "$TUFT_CONFIG_B64" | base64 -d > /tmp/tuft_config.yaml
mkdir -p /tmp/ckpt
exec "$VENV/bin/python" -m tuft launch --host 0.0.0.0 --port 10610 --config /tmp/tuft_config.yaml \
  --checkpoint-dir /tmp/ckpt
