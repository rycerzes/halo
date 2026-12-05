# Create (or update) and start an episode-worker job: <replicas> CPU replicas that drain one queue on an Azure
# Files share, against one TuFT server, without a sandbox (Container Apps can't run bwrap).
#   bash launch_episode_workers.sh <resource-group> <environment> <job> <env-storage-name> <queue> <replicas> \
#        <tuft-url> <env-file>
# <env-file> (kept out of git) supplies TUFT_API_KEY and AGENT_API_KEY. Needs a logged-in az CLI.
set -euo pipefail
RG=${1:?resource group}
ENV_NAME=${2:?container apps environment}
JOB=${3:?job name}
export STORAGE=${4:?environment storage name of the Azure Files share}
export QUEUE=${5:?queue name}
export REPLICAS=${6:?replicas}
export TUFT_URL=${7:?tuft url}
ENV_FILE=${8:?env file with TUFT_API_KEY and AGENT_API_KEY}
here=$(cd "$(dirname "$0")" && pwd)
pkg_root=$(cd "$here/../.." && pwd)

set -a
# shellcheck disable=SC1090
source <(grep -E '^(TUFT_API_KEY|AGENT_API_KEY)=' "$ENV_FILE")
set +a
: "${TUFT_API_KEY:?missing in env file}" "${AGENT_API_KEY:?missing in env file}"
export PKG_B64=$(tar -C "$pkg_root" --no-xattrs --exclude='__pycache__' --exclude='.pytest_cache' -czf - pyproject.toml src 2>/dev/null | base64 | tr -d '\n')
export ENTRY_B64=$(base64 < "$here/episode_worker.sh" | tr -d '\n')
export ENV_ID=$(az containerapp env show -g "$RG" -n "$ENV_NAME" --query id -o tsv)
export LOCATION=$(az containerapp env show -g "$RG" -n "$ENV_NAME" --query location -o tsv)

spec=$(mktemp)
chmod 600 "$spec"
trap 'rm -f "$spec"' EXIT
python3 - "$spec" <<'EOF'
import json, os, sys
env = os.environ
replicas = int(env["REPLICAS"])
spec = {
    "location": env["LOCATION"],
    "properties": {
        "environmentId": env["ENV_ID"],
        "workloadProfileName": "Consumption",
        "configuration": {
            "triggerType": "Manual",
            "replicaTimeout": 6 * 3600,
            "replicaRetryLimit": 0,
            "manualTriggerConfig": {"parallelism": replicas, "replicaCompletionCount": replicas},
            "secrets": [
                {"name": "pkg", "value": env["PKG_B64"]},
                {"name": "tuftkey", "value": env["TUFT_API_KEY"]},
                {"name": "agentkey", "value": env["AGENT_API_KEY"]},
            ],
        },
        "template": {
            "containers": [{
                "name": "worker",
                "image": "docker.io/library/python:3.12-bookworm",
                "command": ["bash", "-c", 'echo "$ENTRY_B64" | base64 -d > /tmp/entry.sh && exec bash /tmp/entry.sh'],
                "env": [
                    {"name": "PKG_B64", "secretRef": "pkg"},
                    {"name": "TUFT_API_KEY", "secretRef": "tuftkey"},
                    {"name": "AGENT_API_KEY", "secretRef": "agentkey"},
                    {"name": "ENTRY_B64", "value": env["ENTRY_B64"]},
                    {"name": "QUEUE", "value": env["QUEUE"]},
                    {"name": "TUFT_URL", "value": env["TUFT_URL"]},
                ],
                "resources": {"cpu": 2, "memory": "4Gi"},
                "volumeMounts": [{"volumeName": "out", "mountPath": "/mnt/out"}],
            }],
            "volumes": [{"name": "out", "storageType": "AzureFile", "storageName": env["STORAGE"]}],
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
