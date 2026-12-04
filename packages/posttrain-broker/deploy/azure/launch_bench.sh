# Create (or update) and start the inner-service benchmark as an Azure Container Apps job on one A100.
#   bash launch_bench.sh <resource-group> <environment> [bench args, ';'-separated runs]
# Needs a logged-in az CLI. The TuFT key is generated per launch and passed as a secret; the job spec holding the
# secrets is written to a private temp file and deleted on exit.
set -euo pipefail
RG=${1:?resource group}
ENV_NAME=${2:?container apps environment}
export BENCH_ARGS=${3:-"--runs 1 --steps 5;--runs 4 --steps 3 --eval-items 50"}
JOB=tuft-bench
here=$(cd "$(dirname "$0")" && pwd)
pkg_root=$(cd "$here/../.." && pwd)

key="tml-$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')"
export TUFT_KEY=$key
export CONFIG_B64=$( { cat "$here/tuft_bench_config.yaml"; printf 'authorized_users:\n  %s: posttrain-broker\n' "$key"; } | base64 | tr -d '\n')
export PKG_B64=$(tar -C "$pkg_root" --exclude='__pycache__' --exclude='.pytest_cache' -czf - pyproject.toml src | base64 | tr -d '\n')
export ENTRY_B64=$(base64 < "$here/bench_entry.sh" | tr -d '\n')
export ENV_ID=$(az containerapp env show -g "$RG" -n "$ENV_NAME" --query id -o tsv)

spec=$(mktemp)
chmod 600 "$spec"
trap 'rm -f "$spec"' EXIT
python3 - "$spec" <<'EOF'
import json, os, sys
env = os.environ
spec = {
    "location": "eastus",
    "properties": {
        "environmentId": env["ENV_ID"],
        "workloadProfileName": "gpu-a100",
        "configuration": {
            "triggerType": "Manual",
            "replicaTimeout": 3600,
            "replicaRetryLimit": 3,
            "manualTriggerConfig": {"parallelism": 1, "replicaCompletionCount": 1},
            "secrets": [
                {"name": "tuftcfg", "value": env["CONFIG_B64"]},
                {"name": "pkg", "value": env["PKG_B64"]},
                {"name": "tuftkey", "value": env["TUFT_KEY"]},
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
