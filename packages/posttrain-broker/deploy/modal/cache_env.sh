# Sourced by the Modal check scripts: point every download and compile cache at the mounted Volume (/cache), so a
# rerun skips the model download, vLLM's torch.compile and CUDA-graph warm-up, and the apt download.
# PB_COLD=1 points them at an empty folder instead, to time a cold start as a judges' rerun has it.
if [ "${PB_COLD:-0}" = 1 ]; then
  CACHE=/tmp/cold-cache
  echo "cache: cold (PB_COLD=1), nothing reused"
else
  CACHE=/cache
fi
# Compiled kernels are reused only on the same image: its tag names their folder, as vLLM's own cache key may not
# cover Halo's vLLM patches. Weights and packages are stored by exact revision and version, so they need no namespace.
IMAGE_TAG=${PB_IMAGE_TAG:-vllm-0.32.0-1.3.0}
export HF_HOME=$CACHE/hf VLLM_CACHE_ROOT=$CACHE/vllm/$IMAGE_TAG TRITON_CACHE_DIR=$CACHE/triton/$IMAGE_TAG
# uv's cache stays on the container's disk: it needs file locks and atomic renames a Volume does not provide.
export UV_CACHE_DIR=/tmp/uv-cache
APT_ARCHIVES=$CACHE/apt
mkdir -p "$HF_HOME" "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR" "$UV_CACHE_DIR" "$APT_ARCHIVES/partial"

cache_sizes() {
  echo "cache sizes ($1): $(for d in hf vllm triton apt; do printf '%s=%s ' "$d" "$(du -sh "$CACHE/$d" 2>/dev/null | cut -f1)"; done)"
}
