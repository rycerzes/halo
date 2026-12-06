#!/usr/bin/env bash
# On a Docker host with an NVIDIA GPU and the NVIDIA Container Toolkit (task 1: an AWS VM), as the judges' rerun
# would: record the host, then run deploy/modal/bwrap_check.sh in the public Halo vLLM image three times: with the
# narrower namespace flags Halo's sandbox doc names, with --privileged (plus the preflight's services-down
# negatives), and with Docker's defaults, where the preflight must stop at the jail. One log per run, plus host.txt.
#   bash deploy/docker/bwrap_check_docker.sh [out dir]   # from packages/posttrain-broker (a checkout or git archive)
# A SOURCE file beside deploy/ (written when the package is archived) names the commit; its line goes in every log.
set -u
PKG=$(cd "$(dirname "$0")/../.." && pwd)
OUT=${1:-/tmp/posttrain-broker-docker}
IMAGE=public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0
NARROW=(--cap-add SYS_ADMIN --security-opt seccomp=unconfined --security-opt apparmor=unconfined)
mkdir -p "$OUT"
stamp=$(date -u +%Y%m%dT%H%M%SZ)
source_line=$(cat "$PKG/SOURCE" 2>/dev/null || git -C "$PKG" rev-parse HEAD 2>/dev/null || echo unknown)

{
  echo "### host, $stamp"
  . /etc/os-release && echo "os: $PRETTY_NAME"
  uname -a
  sysctl kernel.apparmor_restrict_unprivileged_userns user.max_user_namespaces kernel.unprivileged_userns_clone 2>&1
  docker version --format 'docker server {{.Server.Version}}, client {{.Client.Version}}'
  nvidia-ctk --version 2>&1 | head -1
  dpkg-query -W nvidia-container-toolkit 2>&1
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
  grep -m1 'model name' /proc/cpuinfo
  echo "cpus $(nproc); $(free -g | awk '/Mem/{print $2" GiB RAM"}')"
  df -h / | tail -1
} > "$OUT/host-$stamp.txt" 2>&1
cat "$OUT/host-$stamp.txt"

s=$(date +%s)
docker pull -q "$IMAGE" > /dev/null
digest=$(docker image inspect --format '{{index .RepoDigests 0}}' "$IMAGE")
echo "pulled $digest in $(( $(date +%s) - s )) s"

run() {
  local mode=$1
  shift
  local log="$OUT/bwrap-docker-$mode-$stamp.log"
  local cmd=(docker run --rm --gpus all --init "$@" -e "PB_RUN_TESTS=${PB_RUN_TESTS:-0}"
    -e "PB_PREFLIGHT_NEGATIVE=${PB_PREFLIGHT_NEGATIVE:-0}" -v "$PKG:/opt/pb-src"
    --entrypoint bash "$digest" /opt/pb-src/deploy/modal/bwrap_check.sh)
  {
    echo "### image $digest"
    echo "### source $source_line"
    echo "### mode $mode"
    echo "### docker run line: ${cmd[*]}"
    echo "### started $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    "${cmd[@]}" 2>&1
    echo "### exit $?"
  } > "$log"
  echo "$mode: $(grep -c '"ok": true' "$log") ok, $(grep -c '"ok": false' "$log") failed," \
    "$(grep -c '^PREFLIGHT ok' "$log") preflight ok, $(grep -c '^PREFLIGHT FAIL' "$log") preflight failed -> $log"
}

run narrow "${NARROW[@]}"
PB_PREFLIGHT_NEGATIVE=1 run privileged --privileged
run defaults  # expected to stop at the preflight's jail check: no SYS_ADMIN
