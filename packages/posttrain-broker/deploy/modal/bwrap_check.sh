#!/usr/bin/env bash
# Runs inside the Modal container. Prints the container spec, installs what the sandbox needs, tries bwrap in its
# smallest form (as root and as nobody), then the 12 checks of check_sandbox.py and the extra isolation probes.
# Prints variable NAMES only, never values.
set -u
source /opt/pb-src/deploy/modal/cache_env.sh
cache_sizes start
t() { date +%s; }
section() { echo; echo "===== $* ====="; }

section "container spec"
uname -a
echo "kernel-reported: $(cat /proc/version 2>&1)"
dmesg 2>/dev/null | head -3 || echo "dmesg: unavailable"
id
grep -E '^(CapInh|CapPrm|CapEff|CapBnd|CapAmb|NoNewPrivs|Seccomp)' /proc/self/status
echo "max_user_namespaces: $(cat /proc/sys/user/max_user_namespaces 2>&1)"
echo "unprivileged_userns_clone: $(cat /proc/sys/kernel/unprivileged_userns_clone 2>&1)"
echo "--- mounts on /proc and /"
awk '$2=="/" || $2 ~ /^\/proc/ {print}' /proc/mounts
echo "--- cpu / mem / gpu"
nproc; free -g | head -2; nvidia-smi -L 2>&1 | head -8
. /etc/os-release && echo "os: $PRETTY_NAME"
echo "python3: $(python3 --version 2>&1) at $(command -v python3)"
echo "env names: $(env | cut -d= -f1 | sort | tr '\n' ' ')"

section "install (timed)"
s=$(t)
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq >/dev/null 2>&1 && apt-get install -y -qq -o dir::cache::archives="$APT_ARCHIVES" bubblewrap procps >/dev/null 2>&1
echo "apt bubblewrap+procps: rc=$? $(( $(t) - s )) s"
bwrap --version
s=$(t)
python3 -m pip install -q --no-cache-dir 'uv==0.13.13' 2>&1 | tail -1
uv venv -q --python "$(command -v python3)" /opt/pb-venv
uv pip install -q --python /opt/pb-venv/bin/python '/opt/pb-src[episode]' 2>&1 | tail -3
uv venv -q --python "$(command -v python3)" /opt/sbx-venv
uv pip install -q --python /opt/sbx-venv/bin/python -r /opt/pb-src/src/posttrain_broker/episode/sandbox-requirements.txt 2>&1 | tail -3
echo "venvs: $(( $(t) - s )) s"
/opt/pb-venv/bin/python -c "import posttrain_broker, minisweagent; print('broker venv ok, mini-swe-agent', minisweagent.__version__)"

section "minimal bwrap (the episode's flags, no python)"
BW=(--unshare-all --die-with-parent --new-session --tmpfs /tmp --proc /proc --dev /dev
    --ro-bind-try /usr /usr --ro-bind-try /bin /bin --ro-bind-try /lib /lib --ro-bind-try /lib64 /lib64
    --ro-bind-try /sbin /sbin --ro-bind-try /etc /etc)
echo "--- as root"
bwrap "${BW[@]}" bash -c 'echo BWRAP_OK uid=$(id -u) pids=$(ls /proc | grep -cE "^[0-9]+$")'; echo "rc=$?"
echo "--- as nobody (user-namespace path)"
setpriv --reuid=65534 --regid=65534 --clear-groups bwrap "${BW[@]}" bash -c 'echo BWRAP_OK uid=$(id -u)'; echo "rc=$?"
echo "--- as root, without --proc (diagnostic only)"
bwrap --unshare-all --die-with-parent --dev /dev --ro-bind /usr /usr --ro-bind-try /bin /bin \
  --ro-bind-try /lib /lib --ro-bind-try /lib64 /lib64 bash -c 'echo BWRAP_NOPROC_OK'; echo "rc=$?"

section "check_sandbox.py (12 checks)"
mkdir -p /home/pbprobe  # so the "host home not visible" check has something to miss
cd /tmp
s=$(t)
/opt/pb-venv/bin/python -m posttrain_broker.episode.check_sandbox --sandbox-python /opt/sbx-venv/bin/python
echo "check_sandbox rc=$? $(( $(t) - s )) s"

section "extra isolation probes (beyond check_sandbox.py)"
/opt/pb-venv/bin/python /opt/pb-src/deploy/modal/sandbox_probes.py --sandbox-python /opt/sbx-venv/bin/python
echo "extra probes rc=$?"

[ "${PB_RUN_TESTS:-1}" = 1 ] || { echo; echo "(unit tests skipped: PB_RUN_TESTS=0)"; cache_sizes end; exit 0; }
section "broker unit tests on Linux (5 min cap)"
uv pip install -q --python /opt/pb-venv/bin/python '/opt/pb-src[dev]' 2>&1 | tail -3
cd /opt/pb-src && timeout 300 /opt/pb-venv/bin/python -I -m pytest -q -p no:cacheprovider tests 2>&1 | tail -15
echo "pytest rc=${PIPESTATUS[0]}"
cache_sizes end
