# Episode worker: installs the broker and a sandbox Python once, then claims episode specs from a queue on the
# mounted Azure Files share until none is left. MODE=all (default: setup, then one worker loop; a Container Apps
# replica), MODE=setup or MODE=loop (a VM runs setup once, then several loops). SANDBOX=local (default; Container Apps
# allows no namespaces, so commands run unsandboxed) or SANDBOX=bwrap (a Linux host where bwrap works). A spec is one line of `posttrain_broker.episode.run` arguments in
# /mnt/out/queues/$QUEUE/<id>.args; claiming is an atomic mkdir of /mnt/out/claims/<id>. Each episode runs on local
# disk (its Unix sockets can't live on SMB) and its result, trajectory and the agent's files go to
# /mnt/out/results/<id>/. Reads from the environment:
#   PKG_B64 or PKG_TAR   the broker package (base64 tar.gz, or the path of the tar.gz)
#   OUT             the mounted share (default /mnt/out)    WORK   local scratch (default /tmp)
#   QUEUE           queue folder name           TUFT_URL, TUFT_API_KEY   the TuFT server for this worker
#   AGENT_API_KEY   the agent model's key
#   MAX_PER_TUFT    episodes at once against one TuFT server, over all workers on the share (default 4)
# Uploaded per episode: status, result.json, trajectory.json, log_tail.txt and episode.log, the top level of the
# workspace as files, and episode.tar.gz with the whole episode folder (files over 50 MB listed, not copied).
# Before anything is copied to the share, every secret value this worker holds is blanked out of the episode's files
# and log (`posttrain_broker.episode.redaction`); if that fails, only the status is uploaded.
set -euo pipefail
export UV_EXCLUDE_NEWER=${UV_EXCLUDE_NEWER:-2026-12-05T00:00:00Z}
OUT=${OUT:-/mnt/out}
W=${WORK:-/tmp}
MODE=${MODE:-all}
SANDBOX=${SANDBOX:-local}
setup() {
  command -v uv > /dev/null 2>&1 && UV=$(command -v uv) || {
    python3 -m pip install --quiet --user uv 2> /dev/null || python3 -m pip install --quiet --user --break-system-packages uv
    UV="$(python3 -m site --user-base)/bin/uv"
  }
  mkdir -p "$W/pkg"
  if [ -n "${PKG_TAR:-}" ]; then tar -xzf "$PKG_TAR" -C "$W/pkg"; else echo "$PKG_B64" | base64 -d | tar -xz -C "$W/pkg"; fi
  "$UV" venv --quiet --python 3.12 "$W/host"
  "$UV" pip install --quiet --python "$W/host/bin/python" "$W/pkg[episode]"
  "$UV" venv --quiet --python 3.12 "$W/sbx"
  "$UV" pip install --quiet --python "$W/sbx/bin/python" -r "$W/pkg/src/posttrain_broker/episode/sandbox-requirements.txt"
  HF_HOME="$W/hf" "$W/sbx/bin/python" -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B')"
  echo "WORKER setup done on $(hostname)"
}
[ "$MODE" = loop ] || setup
[ "$MODE" = setup ] && exit 0
local_flag=--local
[ "$SANDBOX" = bwrap ] && local_flag=""
mkdir -p "$OUT/claims" "$OUT/results"
# Slots: at most MAX_PER_TUFT episodes share one TuFT server, however many workers drain its queue. A slot is an
# atomic mkdir on the share, held for one episode; one older than 2 h belonged to a worker that died mid-episode.
# On Dec 6 (A100 servers) a median optimizer step took 35 s at 3-4 episodes per server, 103 s at 5-6 and 172 s at
# 7-8, where TuFT also ran out of GPU memory; see evaluate.MAX_EPISODES_PER_TUFT.
MAX_PER_TUFT=${MAX_PER_TUFT:-4}
slot_root="$OUT/slots/$(printf '%s' "$TUFT_URL" | sha256sum | cut -c1-12)"
slot=""
acquire_slot() {
  mkdir -p "$slot_root"
  while true; do
    find "$slot_root" -mindepth 1 -maxdepth 1 -type d -mmin +120 -exec rm -rf {} + 2> /dev/null || true
    for i in $(seq 1 "$MAX_PER_TUFT"); do
      if mkdir "$slot_root/$i" 2> /dev/null; then
        slot="$slot_root/$i"
        echo "$(hostname) $$ $(date -u +%FT%TZ)" > "$slot/owner"
        return
      fi
    done
    sleep 20
  done
}
release_slot() { if [ -n "$slot" ]; then rm -rf "$slot"; slot=""; fi; }
trap release_slot EXIT
while true; do
  acquire_slot
  claimed=""
  for spec in "$OUT/queues/$QUEUE"/*.args; do
    [ -e "$spec" ] || break
    id=$(basename "$spec" .args)
    if mkdir "$OUT/claims/$id" 2> /dev/null; then claimed=$id; break; fi
  done
  [ -n "$claimed" ] || { release_slot; echo "WORKER queue $QUEUE empty"; exit 0; }
  args=$(cat "$OUT/queues/$QUEUE/$claimed.args")
  local_out=$W/ep/$claimed
  dest="$OUT/results/$claimed"
  rm -rf "$local_out"  # left over from an interrupted earlier attempt at the same episode
  mkdir -p "$dest"
  echo "EPISODE_START $claimed $args"
  # shellcheck disable=SC2086
  code=0
  HF_HOME="$W/hf" MSWEA_SILENT_STARTUP=1 "$W/host/bin/python" -W ignore -m posttrain_broker.episode.run $args \
    $local_flag --out "$local_out" --tuft-url "$TUFT_URL" --sandbox-python "$W/sbx/bin/python" --hf-home "$W/hf" \
    > "$W/$claimed.log" 2>&1 || code=$?
  # 3: a service failed (run.py's INFRA_EXIT), so the episode says nothing about the agent and is rerun.
  release_slot
  case $code in 0) status=done ;; 3) status=infra ;; *) status=failed ;; esac
  if "$W/host/bin/python" -m posttrain_broker.episode.redaction "$local_out" "$W/$claimed.log"; then
    tail -n 60 "$W/$claimed.log" > "$dest/log_tail.txt"
    cp "$W/$claimed.log" "$dest/episode.log"
    for f in result.json trajectory.json; do [ -f "$local_out/$f" ] && cp "$local_out/$f" "$dest/"; done
    # The whole episode folder (the agent's data files and subfolders too), for audits after the fact; a file over
    # 50 MB is listed instead of copied, so a stray checkpoint cannot fill the share.
    (cd "$local_out" && find . -type f -size +50M > "$dest/skipped_over_50mb.txt" &&
      find . -type f ! -size +50M -print0 | tar -czf "$dest/episode.tar.gz" --null -T -)
    if [ -d "$local_out/workspace" ]; then
      mkdir -p "$dest/workspace"
      find "$local_out/workspace" -maxdepth 1 -type f \( -name '*.py' -o -name '*.md' -o -name '*.txt' \) -size -2M \
        -exec cp {} "$dest/workspace/" \;
    fi
  else
    status=unredacted  # nothing but the status leaves this machine
  fi
  rm -f "$W/$claimed.log"
  echo "$status" > "$dest/status"
  echo "EPISODE_END $claimed $status"
  rm -rf "$local_out"
done
