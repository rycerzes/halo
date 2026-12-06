#!/usr/bin/env bash
# Runs inside the Modal container: start TuFT (GPU 1) and vLLM with Lightning (GPU 0), wait for both, then load them.
set -u
t() { date +%s; }
section() { echo; echo "===== $* ====="; }
START=$(t)
MODEL=nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
source /opt/pb-src/deploy/modal/cache_env.sh
mkdir -p /tmp/ckpt
cache_sizes start

section "node"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
echo "cpus $(nproc); $(free -g | awk '/Mem/{print $2" GiB RAM"}')"

# The image's own variables are for its vLLM 0.32: PYTHONPATH loads Halo's patches and UV_OVERRIDE pins its
# versions. Neither may reach TuFT's own torch 2.11 + vLLM 0.24 or the probe's venv.
CLEAN=(env -u PYTHONPATH -u UV_OVERRIDE -u UV_INDEX_STRATEGY -u UV_BREAK_SYSTEM_PACKAGES -u UV_COMPILE_BYTECODE)

section "TuFT install (background, timed)"
python3 -m pip install -q --no-cache-dir 'uv==0.13.13' 2>&1 | grep -v notice
(
  s=$(t)
  "${CLEAN[@]}" UV_EXCLUDE_NEWER=2026-12-04T00:00:00Z uv venv -q --python "$(command -v python3)" /opt/tuft-venv &&
    "${CLEAN[@]}" UV_EXCLUDE_NEWER=2026-12-04T00:00:00Z uv pip install -q --python /opt/tuft-venv/bin/python 'tuft==0.2.2' &&
    echo "TUFT_INSTALLED $(( $(t) - s )) s"
) > /tmp/tuft_install.log 2>&1 &
INSTALL_PID=$!
(
  "${CLEAN[@]}" uv venv -q --python "$(command -v python3)" /opt/probe-venv &&
    "${CLEAN[@]}" uv pip install -q --python /opt/probe-venv/bin/python 'tinker>=0.25,<0.26' numpy httpx transformers jinja2
) > /tmp/probe_install.log 2>&1 &
PROBE_PID=$!

section "vLLM boot (GPU 0)"
s=$(t)
CUDA_VISIBLE_DEVICES=0 vllm serve "$MODEL" --served-model-name lightning --host 127.0.0.1 --port 8000 \
  --mamba-ssm-cache-dtype float32 --reasoning-parser nemotron_v3 --tool-call-parser qwen3_coder \
  --max-model-len 65536 > /tmp/vllm.log 2>&1 &
VLLM_PID=$!
until curl -sf http://127.0.0.1:8000/health > /dev/null; do
  if ! kill -0 $VLLM_PID 2>/dev/null; then echo "VLLM DIED"; tail -40 /tmp/vllm.log; exit 1; fi
  if [ $(( $(t) - s )) -gt 1800 ]; then echo "VLLM BOOT TIMEOUT"; tail -40 /tmp/vllm.log; exit 1; fi
  sleep 5
done
echo "VLLM_READY $(( $(t) - s )) s (download + load + compile)"
grep -E "Loading weights took|Model loading took|KV cache|Maximum concurrency|CUDA graph" /tmp/vllm.log | tail -6

section "TuFT boot (GPU 1)"
wait $INSTALL_PID; cat /tmp/tuft_install.log | tail -5
grep -q TUFT_INSTALLED /tmp/tuft_install.log || { echo "TUFT INSTALL FAILED"; exit 1; }
KEY="tml-$(python3 -c 'import secrets; print(secrets.token_urlsafe(18))')"
cat > /tmp/tuft_config.yaml <<EOF
checkpoint_dir: /tmp/ckpt
model_owner: posttrain-broker
supported_models:
  - model_name: Qwen/Qwen3-0.6B
    model_path: Qwen/Qwen3-0.6B
    max_model_len: 4096
    tensor_parallel_size: 1
    colocate: true
    sampling_memory_fraction: 0.4
    max_lora_rank: 32
    max_loras: 32
persistence:
  mode: DISABLE
telemetry:
  enabled: false
authorized_users:
  $KEY: posttrain-broker
EOF
s=$(t)
CUDA_VISIBLE_DEVICES=1 "${CLEAN[@]}" /opt/tuft-venv/bin/python -m tuft launch --host 127.0.0.1 --port 10610 \
  --config /tmp/tuft_config.yaml --checkpoint-dir /tmp/ckpt > /tmp/tuft.log 2>&1 &
TUFT_PID=$!
until curl -sf http://127.0.0.1:10610/api/v1/healthz > /dev/null; do
  if ! kill -0 $TUFT_PID 2>/dev/null; then echo "TUFT DIED"; tail -40 /tmp/tuft.log; exit 1; fi
  if [ $(( $(t) - s )) -gt 900 ]; then echo "TUFT BOOT TIMEOUT"; tail -40 /tmp/tuft.log; exit 1; fi
  sleep 5
done
echo "TUFT_READY $(( $(t) - s )) s"
echo "SETUP_TOTAL $(( $(t) - START )) s"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader

section "load probe"
wait $PROBE_PID || { echo "PROBE VENV FAILED"; tail -20 /tmp/probe_install.log; exit 1; }
TUFT_URL=http://127.0.0.1:10610 TUFT_KEY=$KEY VLLM_URL=http://127.0.0.1:8000/v1 "${CLEAN[@]}" \
  /opt/probe-venv/bin/python /opt/pb-src/deploy/modal/load_probe.py
echo "probe rc=$?"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader

section "server errors"
grep -i -E "error|traceback|out of memory" /tmp/vllm.log | grep -v -i "error_rate" | tail -10 || true
grep -i -E "error|traceback|out of memory" /tmp/tuft.log | tail -10 || true
cache_sizes end
echo "TOTAL $(( $(t) - START )) s"
