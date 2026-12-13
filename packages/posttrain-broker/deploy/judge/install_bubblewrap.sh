#!/usr/bin/env bash
# Install the episode sandbox's bwrap at a pinned version on the public Halo vLLM image (Ubuntu 24.04, x86_64),
# which does not ship it: bash install_bubblewrap.sh
# The .deb comes from Launchpad's permanent file store and must match its sha256, so a judges' rerun installs the
# same bytes whatever Ubuntu has published since. Its dependencies (libc6, libcap2, libselinux1) are in the image.
set -euo pipefail
VERSION=0.9.0-1ubuntu0.3
SHA256=2461f1beee9cb04c8942739fe1a2b37e7b7c2a3d518f0779dc75f9245baa3094
if command -v bwrap >/dev/null && [ "$(dpkg-query -W -f='${Version}' bubblewrap 2>/dev/null)" = "$VERSION" ]; then
  echo "bubblewrap $VERSION already installed"
  exit 0
fi
deb=$(mktemp --suffix=.deb)
trap 'rm -f "$deb"' EXIT
# Launchpad's file store returned 502 for two smoke runs in a row (Dec 9); the Ubuntu archive pool serves the same
# file, and the sha256 below decides either way. Each source is retried with backoff.
sources=(
  "https://launchpad.net/ubuntu/+archive/primary/+files/bubblewrap_${VERSION}_amd64.deb"
  "http://archive.ubuntu.com/ubuntu/pool/main/b/bubblewrap/bubblewrap_${VERSION}_amd64.deb"
  "http://security.ubuntu.com/ubuntu/pool/main/b/bubblewrap/bubblewrap_${VERSION}_amd64.deb"
)
fetched=0
for url in "${sources[@]}"; do
  if curl -fsSL --retry 4 --retry-delay 5 --retry-all-errors --max-time 120 -o "$deb" "$url" \
    && echo "$SHA256  $deb" | sha256sum -c --quiet; then
    fetched=1
    break
  fi
  echo "bubblewrap: $url failed, trying the next source" >&2
done
[ "$fetched" = 1 ] || { echo "bubblewrap: no source served $VERSION with the pinned sha256" >&2; exit 1; }
dpkg -i "$deb" >/dev/null
echo "bubblewrap $VERSION installed: $(bwrap --version)"
