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
curl -fsSL -o "$deb" "https://launchpad.net/ubuntu/+archive/primary/+files/bubblewrap_${VERSION}_amd64.deb"
echo "$SHA256  $deb" | sha256sum -c --quiet
dpkg -i "$deb" >/dev/null
echo "bubblewrap $VERSION installed: $(bwrap --version)"
