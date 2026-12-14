#!/usr/bin/env bash
# Quick-Tune zips are plain git objects (not LFS) in the HPO-B authors' data repo. Pinned commit.
set -euo pipefail
DEST="$(cd "$(dirname "$0")/.." && pwd)/data/raw/quicktune"
mkdir -p "$DEST"
TMP="$(mktemp -d)"
GIT_LFS_SKIP_SMUDGE=1 git clone --quiet https://github.com/sebastianpinedaar/hpo-data "$TMP/hpo-data"
git -C "$TMP/hpo-data" checkout --quiet 6b9b6f54aeaad010760bba8f16ca0f070adcd63c
cp "$TMP/hpo-data/"{micro,mini,extended}.zip "$DEST/"
rm -rf "$TMP"
echo "Quick-Tune zips in $DEST (checksums verified at build time)"
