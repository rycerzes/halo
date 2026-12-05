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
while true; do
  claimed=""
  for spec in "$OUT/queues/$QUEUE"/*.args; do
    [ -e "$spec" ] || break
    id=$(basename "$spec" .args)
    if mkdir "$OUT/claims/$id" 2> /dev/null; then claimed=$id; break; fi
  done
  [ -n "$claimed" ] || { echo "WORKER queue $QUEUE empty"; exit 0; }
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
  case $code in 0) status=done ;; 3) status=infra ;; *) status=failed ;; esac
  tail -n 60 "$W/$claimed.log" > "$dest/log_tail.txt"
  for f in result.json trajectory.json; do [ -f "$local_out/$f" ] && cp "$local_out/$f" "$dest/"; done
  if [ -d "$local_out/workspace" ]; then
    mkdir -p "$dest/workspace"
    find "$local_out/workspace" -maxdepth 1 -type f \( -name '*.py' -o -name '*.md' -o -name '*.txt' \) -size -2M \
      -exec cp {} "$dest/workspace/" \;
  fi
  echo "$status" > "$dest/status"
  echo "EPISODE_END $claimed $status"
  rm -rf "$local_out"
done
