#!/usr/bin/env bash
# Remote eval layout, latency from an AWS host (handoff sourasish-remote-eval.md, task 1). Runs inside the public Halo
# vLLM image with Docker's DEFAULT flags (no --cap-add, no --privileged, no --gpus), as the judges' node container:
#   docker run --init --entrypoint bash -e MODAL_TOKEN_ID -e MODAL_TOKEN_SECRET -e PB_HOST_INFO \
#     -v <posttrain-broker checkout>:/opt/pb-src:ro -v <out dir>:/out \
#     public.ecr.aws/whitecircle/halo@sha256:<digest> /opt/pb-src/deploy/aws/latency_check.sh
# (--entrypoint: the image's own is `vllm serve`; it grants nothing. Without --rm the logs survive a failure.)
# In order: what the container may do; TLS connect time to Modal's API; the Modal region a sandbox lands in; then
# deploy/modal/remote_spike.py --gpu L4 --park-minutes 6 (relay round trips, TuFT calls) and remote_episode.py
# --gpu L4 (the scripted-starter episode on st_kind). Everything goes to /out. Prints variable NAMES only.
set -u
OUT=/out
mkdir -p "$OUT"
exec > >(tee -a "$OUT/latency_check.log") 2>&1
t() { date +%s; }
section() { echo; echo "===== $(date -u +%H:%M:%S) $* ====="; }
START=$(t)

section "container"
echo "uid $(id -u); $(grep -E '^(CapEff|Seccomp|NoNewPrivs):' /proc/self/status | tr '\n' ' ')"
echo "host: ${PB_HOST_INFO:-not given}"
for v in MODAL_TOKEN_ID MODAL_TOKEN_SECRET; do [ -n "${!v:-}" ] && echo "$v set" || { echo "$v MISSING"; exit 2; }; done

section "install (uv, the package with its episode extras, modal 1.6.2)"
s=$(t)
cp -r /opt/pb-src /tmp/pb-src
CLEAN=(env -u PYTHONPATH -u UV_OVERRIDE -u UV_INDEX_STRATEGY -u UV_BREAK_SYSTEM_PACKAGES -u UV_COMPILE_BYTECODE)
python3 -m pip install -q --no-cache-dir --root-user-action=ignore 'uv==0.13.13'
"${CLEAN[@]}" uv venv -q --python "$(command -v python3)" /opt/node
"${CLEAN[@]}" uv pip install -q --python /opt/node/bin/python -e '/tmp/pb-src[episode]' 'modal==1.6.2'
echo "installs: $(( $(t) - s )) s"
PY=("${CLEAN[@]}" /opt/node/bin/python)

section "TLS connect to api.modal.com, 10 times"
"${PY[@]}" - <<'EOF' | tee "$OUT/modal-api-connect.json"
import json, socket, ssl, statistics, time
ms = []
for _ in range(10):
    t = time.monotonic()
    with socket.create_connection(("api.modal.com", 443), timeout=10) as raw:
        with ssl.create_default_context().wrap_socket(raw, server_hostname="api.modal.com"):
            ms.append((time.monotonic() - t) * 1000)
print(json.dumps({"tls_connect_ms": [round(x, 1) for x in ms], "median": round(statistics.median(ms), 1)}))
EOF

section "where a Modal sandbox lands"
"${PY[@]}" - <<'EOF' | tee "$OUT/modal-region.txt"
import modal
app = modal.App.lookup("pb-remote-spike", create_if_missing=True)
sb = modal.Sandbox.create("bash", "-c", "env | grep -E '^MODAL_(REGION|CLOUD_PROVIDER)=' | sort", app=app,
                          image=modal.Image.debian_slim(), timeout=120)
sb.wait()
print(sb.stdout.read().strip() or "no MODAL_REGION/MODAL_CLOUD_PROVIDER in the sandbox")
EOF

cd /tmp/pb-src
section "remote_spike.py --gpu L4 --park-minutes 6"
s=$(t)
"${PY[@]}" deploy/modal/remote_spike.py --gpu L4 --park-minutes 6 --out "$OUT/spike"
echo "remote_spike rc=$? $(( $(t) - s )) s"

section "remote_episode.py --gpu L4 (scripted starter, st_kind)"
s=$(t)
"${PY[@]}" deploy/modal/remote_episode.py --gpu L4 --out "$OUT/episode"
echo "remote_episode rc=$? $(( $(t) - s )) s"
echo "TOTAL $(( $(t) - START )) s"
