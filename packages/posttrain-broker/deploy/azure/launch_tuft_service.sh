# Create (or update) TuFT as a long-lived Azure Container App on one serverless A100, reachable over HTTPS.
#   bash launch_tuft_service.sh <resource-group> <environment> <app> <model> <env-file>
# The app scales to zero after 30 idle minutes (training state is lost then: finish an episode batch first) and
# takes a few minutes to cold start. A fresh TuFT key is generated per launch; the URL and the key are appended to
# <env-file> (keep it out of git) as TUFT_URL_<APP> / TUFT_KEY_<APP> (APP upper-cased, - as _). MAX_LORAS (default
# 32) caps the adapters the server holds at once: each concurrent episode can hold several. WORKLOAD_PROFILE (default
# gpu-a100, the serverless A100 profile, 2 at a time per environment) can name a dedicated A100 profile instead.
# Needs a logged-in az CLI.
set -euo pipefail
RG=${1:?resource group}
ENV_NAME=${2:?container apps environment}
APP=${3:?app name}
export MODEL=${4:?base model}
ENV_FILE=${5:?env file for the url and key}
here=$(cd "$(dirname "$0")" && pwd)

key="tml-$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')"
export TUFT_KEY=$key
# A changed secret alone does not roll a new revision, so the running server would keep the old key. The key's hash
# in the template forces a new revision whenever the key changes.
export KEY_ID=$(printf '%s' "$key" | shasum -a 256 | cut -c1-12)
MAX_LORAS=${MAX_LORAS:-32}
export WORKLOAD_PROFILE=${WORKLOAD_PROFILE:-gpu-a100}
export CONFIG_B64=$( { sed -e "s#Qwen/Qwen3-0.6B#$MODEL#g" -e "s#max_loras: 8#max_loras: $MAX_LORAS#" "$here/tuft_bench_config.yaml"; printf 'authorized_users:\n  %s: posttrain-broker\n' "$key"; } | base64 | tr -d '\n')
export ENTRY_B64=$(base64 < "$here/tuft_service_entry.sh" | tr -d '\n')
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
        "workloadProfileName": env["WORKLOAD_PROFILE"],
        "configuration": {
            "activeRevisionsMode": "Single",
            "ingress": {"external": True, "targetPort": 10610, "transport": "auto", "allowInsecure": False},
            "secrets": [{"name": "tuftcfg", "value": env["CONFIG_B64"]}],
        },
        "template": {
            "containers": [{
                "name": "tuft",
                "image": "docker.io/library/python:3.12-bookworm",
                "command": ["bash", "-c", 'echo "$ENTRY_B64" | base64 -d > /tmp/entry.sh && exec bash /tmp/entry.sh'],
                "env": [
                    {"name": "TUFT_CONFIG_B64", "secretRef": "tuftcfg"},
                    {"name": "ENTRY_B64", "value": env["ENTRY_B64"]},
                    {"name": "TUFT_KEY_ID", "value": env["KEY_ID"]},
                ],
                "resources": {"cpu": 24, "memory": "220Gi"},
                # Install plus model load takes a few minutes; allow up to 20 before the replica is restarted.
                "probes": [{"type": "Startup", "tcpSocket": {"port": 10610}, "periodSeconds": 60,
                            "failureThreshold": 20, "initialDelaySeconds": 30}],
            }],
            "scale": {"minReplicas": 0, "maxReplicas": 1, "cooldownPeriod": 1800,
                      "rules": [{"name": "http", "http": {"metadata": {"concurrentRequests": "100"}}}]},
        },
    },
}
json.dump(spec, open(sys.argv[1], "w"))
EOF
if az containerapp show -g "$RG" -n "$APP" > /dev/null 2>&1; then
  az containerapp update -g "$RG" -n "$APP" --yaml "$spec" > /dev/null
else
  az containerapp create -g "$RG" -n "$APP" --yaml "$spec" > /dev/null
fi
url="https://$(az containerapp show -g "$RG" -n "$APP" --query properties.configuration.ingress.fqdn -o tsv)"
umask 077
name=$(echo "$APP" | tr '[:lower:]-' '[:upper:]_')
{ echo "TUFT_URL_$name=$url"; echo "TUFT_KEY_$name=$key"; } >> "$ENV_FILE"
echo "$url"
