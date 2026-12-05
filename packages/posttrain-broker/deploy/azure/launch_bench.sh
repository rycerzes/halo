# Create (or update) and start the inner-service benchmark as an Azure Container Apps job on one A100.
#   bash launch_bench.sh <resource-group> <environment> <job> <model> "<bench args, ';'-separated runs>"
# Runs log to trackio project <job>-<UTC time> in the private bucket $TRACKIO_BUCKET (default
# rycerzes/posttrain-inner-runs) when HF_TOKEN is set in the calling shell.
# Needs a logged-in az CLI. The TuFT key is generated per launch and passed as a secret; the job spec holding the
# secrets is written to a private temp file and deleted on exit.
set -euo pipefail
RG=${1:?resource group}
ENV_NAME=${2:?container apps environment}
JOB=${3:?job name}
export MODEL=${4:?base model}
export BENCH_ARGS=${5:?bench args}
export BENCH_ARGS="$BENCH_ARGS"
export TRACKIO_BUCKET=${TRACKIO_BUCKET:-rycerzes/posttrain-inner-runs}
export TRACKIO_PROJECT="$JOB-$(date -u +%Y%m%d-%H%M)"
export HF_TOKEN=${HF_TOKEN:-}
export REPLICA_TIMEOUT=${REPLICA_TIMEOUT:-3600}
here=$(cd "$(dirname "$0")" && pwd)
pkg_root=$(cd "$here/../.." && pwd)

key="tml-$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')"
export TUFT_KEY=$key
export CONFIG_B64=$( { sed "s#Qwen/Qwen3-0.6B#$MODEL#g" "$here/tuft_bench_config.yaml"; printf 'authorized_users:\n  %s: posttrain-broker\n' "$key"; } | base64 | tr -d '\n')
export PKG_B64=$(tar -C "$pkg_root" --exclude='__pycache__' --exclude='.pytest_cache' -czf - pyproject.toml src | base64 | tr -d '\n')
export ENTRY_B64=$(base64 < "$here/bench_entry.sh" | tr -d '\n')
export ENV_ID=$(az containerapp env show -g "$RG" -n "$ENV_NAME" --query id -o tsv)
export LOCATION=$(az containerapp env show -g "$RG" -n "$ENV_NAME" --query location -o tsv)

spec=$(mktemp)
chmod 600 "$spec"
trap 'rm -f "$spec"' EXIT
python3 - "$spec" <<'EOF'
import json, os, sys
env = os.environ
spec = {
    "location": env["LOCATION"],
    "properties": {
        "environmentId": env["ENV_ID"],
        "workloadProfileName": "gpu-a100",
        "configuration": {
            "triggerType": "Manual",
            "replicaTimeout": int(env.get("REPLICA_TIMEOUT", "3600")),
            "replicaRetryLimit": 5,  # serverless GPU cold starts fail the first attempts
            "manualTriggerConfig": {"parallelism": 1, "replicaCompletionCount": 1},
            "secrets": [
                {"name": "tuftcfg", "value": env["CONFIG_B64"]},
                {"name": "pkg", "value": env["PKG_B64"]},
                {"name": "tuftkey", "value": env["TUFT_KEY"]},
                {"name": "hftoken", "value": env["HF_TOKEN"] or "unset"},
            ],
        },
        "template": {
            "containers": [{
                "name": "bench",
                "image": "docker.io/library/python:3.12-bookworm",
                "command": ["bash", "-c", 'echo "$ENTRY_B64" | base64 -d > /tmp/entry.sh && exec bash /tmp/entry.sh'],
                "env": [
                    {"name": "TUFT_CONFIG_B64", "secretRef": "tuftcfg"},
                    {"name": "PKG_B64", "secretRef": "pkg"},
                    {"name": "TUFT_API_KEY", "secretRef": "tuftkey"},
                    {"name": "ENTRY_B64", "value": env["ENTRY_B64"]},
                    {"name": "BENCH_ARGS", "value": env["BENCH_ARGS"]},
                    {"name": "BASE_MODEL", "value": env["MODEL"]},
                    {"name": "HF_TOKEN", "secretRef": "hftoken"},
                    *(
                        [{"name": "TRACKIO_PROJECT", "value": env["TRACKIO_PROJECT"]},
                         {"name": "TRACKIO_BUCKET", "value": env["TRACKIO_BUCKET"]}]
                        if env["HF_TOKEN"] else []
                    ),
                ],
                "resources": {"cpu": 24, "memory": "220Gi"},
            }],
        },
    },
}
json.dump(spec, open(sys.argv[1], "w"))
EOF
if az containerapp job show -g "$RG" -n "$JOB" > /dev/null 2>&1; then
  az containerapp job update -g "$RG" -n "$JOB" --yaml "$spec" > /dev/null
else
  az containerapp job create -g "$RG" -n "$JOB" --yaml "$spec" > /dev/null
fi
az containerapp job start -g "$RG" -n "$JOB" --query name -o tsv
echo "trackio project: $TRACKIO_PROJECT"
