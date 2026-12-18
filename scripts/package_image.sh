#!/usr/bin/env bash
# Packs a built image into one password-protected file for sharing.
# Encryption: AES-256 with a passphrase (gpg asks for it twice).
#
#   scripts/package_image.sh                       # scholar-agent:cpu -> scholar-agent-cpu.tar.gz.gpg
#   scripts/package_image.sh scholar-agent:cuda    # the GPU image instead
#
# The recipient loads it with:
#   gpg --decrypt scholar-agent-cpu.tar.gz.gpg | gunzip | docker load
set -euo pipefail

image="${1:-scholar-agent:cpu}"
out="${2:-$(echo "$image" | tr ':/' '--').tar.gz.gpg}"

docker image inspect "$image" > /dev/null 2>&1 || { echo "No image named $image. Build it first." >&2; exit 1; }

# Refuse to package an image that contains a .env file
if docker run --rm --entrypoint sh "$image" -c 'test -e /app/.env'; then
  echo "ERROR: $image contains /app/.env. Rebuild it (check .dockerignore)." >&2
  exit 1
fi

echo "Packing $image into $out (this takes a few minutes) ..."
docker save "$image" | gzip | gpg --symmetric --cipher-algo AES256 --output "$out"
echo "Done: $out ($(du -h "$out" | cut -f1)). Share the passphrase separately from the file."
