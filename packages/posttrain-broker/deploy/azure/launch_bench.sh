# Create (or update) and start the inner-service benchmark as an Azure Container Apps job on one A100.
#   bash launch_bench.sh <resource-group> <environment> [bench args, ';'-separated runs]
# Needs a logged-in az CLI. The TuFT key is generated per launch and passed as a secret.
set -euo pipefail
RG=${1:?resource group}
ENV_NAME=${2:?container apps environment}
BENCH_ARGS=${3:-"--runs 1 --steps 5;--runs 4 --steps 3 --eval-items 50"}
JOB=tuft-bench
IMAGE=ghcr.io/agentscope-ai/tuft:0.2.2
here=$(cd "$(dirname "$0")" && pwd)
pkg_root=$(cd "$here/../.." && pwd)

key="tml-$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')"
config_b64=$( { cat "$here/tuft_bench_config.yaml"; printf 'authorized_users:\n  %s: posttrain-broker\n' "$key"; } | base64 | tr -d '\n')
pkg_b64=$(tar -C "$pkg_root" --exclude='__pycache__' --exclude='.pytest_cache' -czf - pyproject.toml src | base64 | tr -d '\n')
entry=$(cat "$here/bench_entry.sh")

common=(
  --image "$IMAGE" --cpu 24 --memory 220Gi --workload-profile-name gpu-a100
  --replica-timeout 3600 --replica-retry-limit 3
  --secrets "tuftcfg=$config_b64" "pkg=$pkg_b64" "tuftkey=$key"
  --env-vars "TUFT_CONFIG_B64=secretref:tuftcfg" "PKG_B64=secretref:pkg" "TUFT_API_KEY=secretref:tuftkey"
             "BENCH_ARGS=$BENCH_ARGS" "HF_HUB_ENABLE_HF_TRANSFER=0"
  --command "bash" --args "-c" "$entry"
)
if az containerapp job show -g "$RG" -n "$JOB" > /dev/null 2>&1; then
  az containerapp job update -g "$RG" -n "$JOB" --image "$IMAGE" --cpu 24 --memory 220Gi \
    --replica-timeout 3600 --replica-retry-limit 3 \
    --set-env-vars "BENCH_ARGS=$BENCH_ARGS" --command "bash" --args "-c" "$entry" > /dev/null
  az containerapp job secret set -g "$RG" -n "$JOB" --secrets "tuftcfg=$config_b64" "pkg=$pkg_b64" "tuftkey=$key" > /dev/null
else
  az containerapp job create -g "$RG" -n "$JOB" --environment "$ENV_NAME" --trigger-type Manual \
    --parallelism 1 --replica-completion-count 1 "${common[@]}" > /dev/null
fi
az containerapp job start -g "$RG" -n "$JOB" --query name -o tsv
