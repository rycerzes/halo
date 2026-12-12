#!/usr/bin/env bash
# Copy one merged checkpoint from Azure to a HuggingFace model repo, on HF Jobs (cpu-xl: 1 TB disk).
# Env: AZ_CONTAINER_URL (https://<acct>.blob.core.windows.net/<container>), CKPT_AZ (folder in the container, e.g.
#   proc3c-sft1/checkpoint-39), REPO_ID (the model repo, created beforehand).
# Secrets: HF_TOKEN (write), AZ_SAS (container SAS with read and list; no leading ?).
# Uploads the weights, config, tokenizer and chat template; leaves out the training state (*.pt, resume_adapter*,
# trainer files, the placeholder README). One shard goes first, so a refused upload (storage quota) stops the job
# before the rest. Checks file count and bytes against Azure, then the repo's file sizes against the local copy.
set -euo pipefail
: "${AZ_CONTAINER_URL:?}" "${CKPT_AZ:?}" "${REPO_ID:?}" "${HF_TOKEN:?}" "${AZ_SAS:?}"
pip install -q "huggingface_hub[hf_xet]==2.1.1"  # 2.x: upload_folder splits and resumes large folders
curl -sL https://aka.ms/downloadazcopy-v10-linux | tar xz -C /tmp
AZ=$(ls /tmp/azcopy_linux_amd64_*/azcopy | head -1)
df -h | sed -n '1p;/\/$/p;/data/p'
M=${WORKDIR:-/tmp}/ckpt
mkdir -p "$M"

t0=$(date +%s)
"$AZ" copy "$AZ_CONTAINER_URL/$CKPT_AZ/*?$AZ_SAS" "$M/" --recursive --log-level=WARNING > /tmp/azcopy.log 2>&1 \
  || { sed -E 's/sig=[^&" ]*/sig=REDACTED/g' /tmp/azcopy.log | tail -20; exit 1; }
remote=$("$AZ" list "$AZ_CONTAINER_URL/$CKPT_AZ?$AZ_SAS" --machine-readable 2>/dev/null \
  | awk -F'Content Length: ' 'NF>1 {n++; s+=$2} END {print n+0, s+0}')
local_n=$(find "$M" -type f | wc -l); local_b=$(find "$M" -type f -printf '%s\n' | awk '{s+=$1} END {print s+0}')
echo "azure: $remote (files bytes); local: $local_n $local_b; $(( $(date +%s) - t0 )) s"
[ "$remote" = "$local_n $local_b" ] || { echo "download incomplete"; exit 1; }

rm -rf "$M/resume_adapter" "$M/resume_adapter.json" "$M/README.md" "$M/trainer_state.json" "$M/moe_expert_token_counts.json"
find "$M" -name '*.pt' -delete
ls -la "$M"

python3 - "$M" <<'EOF'
import os, sys, time
from pathlib import Path
from huggingface_hub import HfApi
m, repo = Path(sys.argv[1]), os.environ["REPO_ID"]
api = HfApi()
first = sorted(m.glob("model-*.safetensors"))[0]
t = time.time()
api.upload_file(path_or_fileobj=first, path_in_repo=first.name, repo_id=repo, commit_message=f"Add {first.name}")
print(f"first shard {first.name} uploaded in {time.time() - t:.0f} s", flush=True)
t = time.time()
api.upload_folder(repo_id=repo, folder_path=m, commit_message="Add the merged checkpoint")
print(f"rest uploaded in {time.time() - t:.0f} s", flush=True)
files = [p for p in m.iterdir() if p.is_file()]  # skip any cache folder the upload leaves
info = {f.path: f.size for f in api.get_paths_info(repo, [p.name for p in files], expand=True)}
bad = [p.name for p in files if info.get(p.name) != p.stat().st_size]
print(f"repo files checked: {len(info)}; size mismatches: {bad}")
sys.exit(1 if bad else 0)
EOF
echo "done in $(( $(date +%s) - t0 )) s"
