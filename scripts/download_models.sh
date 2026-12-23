#!/usr/bin/env bash
# Download and SHA-256 verify Meta's official Muse Glimmer 1.5 INT4 target,
# DFlash-2 drafter and INT4 vision projector for the Linux launcher.
#
# Usage: scripts/download_models.sh [--models-dir DIR]
# Environment: MODELS_DIR (default: <repo>/models)
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${MODELS_DIR:-$ROOT/models}"
REV="916bf4e6737f6e99751310a7d4c569f21da516aa"
BASE="https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/${REV}"

NAMES=(
  "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
  "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
  "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"
)
SHAS=(
  "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91"
  "f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2"
  "7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827"
)

die() { echo "error: $*" >&2; exit 1; }
usage() { echo "Usage: scripts/download_models.sh [--models-dir DIR]"; }

while (($#)); do
  case "$1" in
    --models-dir) [[ $# -ge 2 ]] || die "--models-dir needs a value"; MODELS_DIR="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown option: $1 (try --help)" ;;
  esac
done

command -v curl >/dev/null 2>&1 || die "curl is missing; install it first"
command -v sha256sum >/dev/null 2>&1 || die "sha256sum is missing; install coreutils first"
mkdir -p "$MODELS_DIR"

for i in "${!NAMES[@]}"; do
  name="${NAMES[$i]}"
  sha="${SHAS[$i]}"
  dest="$MODELS_DIR/$name"
  if [[ -f "$dest" && "$(sha256sum "$dest" | awk '{print $1}')" == "$sha" ]]; then
    echo "[models] OK $name (already verified)"
    continue
  fi
  echo "[models] downloading $name..."
  part="$dest.part"
  if ! curl -fL --retry 5 --retry-delay 2 -C - -o "$part" "$BASE/$name"; then
    die "download failed for $name; re-run to resume"
  fi
  got="$(sha256sum "$part" | awk '{print $1}')"
  if [[ "$got" != "$sha" ]]; then
    die "SHA-256 mismatch for $name: expected $sha, got $got. Delete $part and retry."
  fi
  mv "$part" "$dest"
  echo "[models] OK $name"
done

echo "[models] all files verified in $MODELS_DIR"
