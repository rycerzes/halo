#!/usr/bin/env bash
# Build the broker tarball that episode workers install, from committed code that matches its upstream branch:
#   bash deploy/build_package.sh <out.tgz> [--allow-dirty]
# Refuses a working tree with uncommitted changes under the package, and a branch behind its upstream or origin/work.
# The Dec 6 key leak came from a batch built from a checkout that had not pulled the sandbox fix. The commit goes into
# the tarball as src/posttrain_broker/BUILD; every result.json records it (`run.harness_version`).
set -euo pipefail
OUT=${1:?output tarball}
ALLOW_DIRTY=${2:-}
pkg_root=$(cd "$(dirname "$0")/.." && pwd)
cd "$pkg_root"
git fetch --quiet
# The branch's upstream, and always origin/work: a feature branch must contain every fix on work.
for upstream in $(git rev-parse --abbrev-ref --symbolic-full-name '@{u}' 2> /dev/null) origin/work; do
  behind=$(git rev-list --count "HEAD..$upstream")
  if [ "$behind" != 0 ]; then
    echo "refusing: $behind commit(s) on $upstream not in HEAD; pull or rebase first" >&2
    exit 1
  fi
done
dirty=$(git status --porcelain -- pyproject.toml src)
if [ -n "$dirty" ] && [ "$ALLOW_DIRTY" != "--allow-dirty" ]; then
  echo "refusing: uncommitted changes in the package (pass --allow-dirty for a development build):" >&2
  echo "$dirty" >&2
  exit 1
fi
build="$(git rev-parse HEAD)${dirty:+-dirty}"
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
cp pyproject.toml "$stage/"
cp -R src "$stage/"
find "$stage" -name '__pycache__' -prune -exec rm -rf {} + -o -name '.pytest_cache' -prune -exec rm -rf {} +
echo "$build" > "$stage/src/posttrain_broker/BUILD"
tar -C "$stage" --no-xattrs -czf "$OUT" pyproject.toml src 2> /dev/null
echo "BUILT $OUT from $build"
