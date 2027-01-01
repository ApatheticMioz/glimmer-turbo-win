#!/usr/bin/env bash
# Native Linux build of glimmer-turbo (llama.cpp pinned commit + 18-patch chain).
#
# Requires: Linux x86_64, an NVIDIA GPU with compute capability 8.0+ (RTX 3090 tested on
# Windows; Linux is still experimental), a recent NVIDIA driver and CUDA toolkit (12.8+,
# 13.1 tested), git, cmake, a C++ compiler, curl and tar.
#
# Usage:
#   scripts/build.sh [--force] [--jobs N] [--cuda-home DIR] [--nvcc PATH]
#                    [--arch 86] [--build-dir DIR] [--source-dir DIR]
#
# Environment:
#   JOBS, CUDA_HOME, NVCC, ARCH, BUILD_DIR, SOURCE_DIR
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_COMMIT="e922afc6eaafefa3aafe1ef5a806643171b46841"
TARBALL_URL="https://github.com/ggml-org/llama.cpp/archive/${LLAMA_COMMIT}.tar.gz"
TARBALL_SHA="f49fc1fd6fb450aa0e2bb1cfdf26530606913c2cd7f6228a3816d499f228ea89"

PATCH_FILES=(
  glimmer-turbo.patch
  glimmer-w8-attn.patch
  glimmer-v030-longctx.patch
  glimmer-nothink-parser.patch
  glimmer-v040-1m-concurrency-sm86.patch
  glimmer-v041-compact-mask-guards.patch
  glimmer-v060-w8a8-hidraft-maskfree-swarm.patch
  glimmer-v070-zero-fallback.patch
  glimmer-v070-srpf-sched.patch
  glimmer-v073-swa-donor-guard.patch
  glimmer-cache-prefix.patch
  glimmer-v080-kv-rows-f16.patch
  glimmer-v080-mmq-requant-q8.patch
  glimmer-v080-dflash-sched-fix.patch
  glimmer-v080-spec-adapt.patch
  glimmer-w8a8-direct-pack.patch
  glimmer-sfx-long-prompt.patch
  glimmer-restore-pp.patch
)
PATCH_SHAS=(
  8c469cf8338ea196b03c36d6c8f84667d71b90280475822e84ecc6e5a961db43
  01fa09db03f070cc35f29c950202ae35fbd4f38d921fa68ecb62350f269b9ead
  c4995644b94060410a863328a4873a0e31d15a9ae2a832028320a0079354ad35
  512332731a4a9e53258951e43c57b5a2b50726d94149e758b8438d17a80997c0
  e6156d592f63691f65a222cacfd5380db022d71eaec3c49bfbe1727e621d4e33
  14a7d8fd2c44d54f76b50f685102cce734d4a374ee8ab2495453fef0b25f418d
  5c4db97a3d4b505110f6ede04eda1a8a61617d894c01fc0c525d7f0a5b27b4bd
  f3f96b80758d7f0d1b69f67cf4bb677ca446018b6d951c082ca467d3e4c5d908
  ae1632c6cf2e71834906247c84a051a2b779e6b66357e1f28ff4e1114c9437a2
  acc27763b9c6775a07ac51d3d347f98c65eab4b01973be639a560035b5e94a67
  250755280aec70b16ac79e429a9ae4e35bc6f56b9241b85e1b1008eaa34c98b8
  f660c28443f39f9e7a9f03990159b64fe6599e1f6d465ee802ae13fd7121306e
  654c03ee51548fc397654e18229d50828dd17bb86e5a385a3086c773a53fabb1
  d2ffc124f6836a97d019d0208b44c91e1e6223fad18f88ff5e6df999d5515b9c
  44952365410023d62b983b0fea309816d41d19e3ef7129eca9a85438fe3847fa
  7b5ebf4006e649613041bd805d6edbd982071231a0aff796e8bf17a069d4da3b
  eeb5c75d78980d2ee3d08bd3348720bd4a7649bb630ea13a3d6740cdb3eb557b
  7c9a94604f9747c974e5a605e7d3b8c247dc97aa6581a444bc5f1006756460d5
)

# Same patched-source hashes verified by scripts/build.ps1. They prove the Linux
# patch application produced byte-identical inputs to the tested Windows build.
CUDA_EXPECTED=(
  "smallops.cu:8ec42e881b937634655bb0a3d425fdf96b037a112ab052f718efc85d8681b1ae"
  "smallops-fattn.cuh:dee3f84edc39d33869156f52e44ccd3591124e4219f0a5504d7f2f9d05fc9e52"
  "smallops-kernels.cuh:6dd86d2ccc12110d05d1a94b6ebdfdd7e14931b0be74567a8569383f4fcea3eb"
  "u4.cu:bf5901ea81f9b63ad5b630e6b4235795afd465a7d7ae5cac5ba7df04430b5a1f"
  "u4-kernels.cuh:085a9e1d5a84279b8889644b48d0330582652716ce21d13fce15a329cadfe2f2"
  "bf16.cu:89b5d5b781cdbf6a5260b3e044139b8dd748143fa92700902490f1dcd8ee2b2f"
  "bf16.cuh:cf27ec022a2b46d4323c87ce1e4135e5716e77c59dea4cfa7eae8239d73a0136"
  "batch-copy.cu:fce09d1db18d57865eb08871c25f4c8727b4de9ca80859350d88861703df0743"
  "glimmer-prefill-w8a8.cu:2845cdbbd42b79de778bc783d8a5a6f9d29f79a1ee86586a1f8913afc6faab5e"
  "hidraft.cu:22bef9623c7ea6ab7cf0846be0c652ae7dac67915776dbd7be8847964d0597a8"
  "hidraft.cuh:7bc92a010a32858c372e96c9eea5083717be45456f4b38c2fa6bf8baee3f00cf"
)

FORCE=0
JOBS="${JOBS:-0}"
CUDA_HOME="${CUDA_HOME:-${CUDA_PATH:-}}"
NVCC="${NVCC:-}"
ARCH="${ARCH:-}"
BUILD_DIR="${BUILD_DIR:-}"
SOURCE_DIR="${SOURCE_DIR:-$ROOT/llama.cpp}"

die() { echo "error: $*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || die "'$1' is missing; install it first"; }

usage() {
  cat <<'EOF'
Usage: scripts/build.sh [--force] [--jobs N] [--cuda-home DIR] [--nvcc PATH]
                        [--arch 86] [--build-dir DIR] [--source-dir DIR]

Fetches pinned llama.cpp e922afc6, verifies and applies the 18-patch chain,
checks patched CUDA source hashes, and compiles llama-server + llama-perplexity
with CUDA for the given architecture (default: detected GPU, else 86).

Options:
  --force            re-extract and re-apply the patches from the pinned tarball
  --jobs N, -j N     build jobs (default: min(nproc, 12))
  --cuda-home DIR    CUDA toolkit root (or env CUDA_HOME)
  --nvcc PATH        nvcc path (or env NVCC)
  --arch NN          CUDA arch without dot (default: nvidia-smi, else 86)
  --build-dir DIR    CMake build dir (default: SOURCE_DIR/build)
  --source-dir DIR   patched llama.cpp source tree (default: ROOT/llama.cpp)
  -h, --help         show this help

Environment: JOBS, CUDA_HOME, NVCC, ARCH, BUILD_DIR, SOURCE_DIR
EOF
}

while (($#)); do
  case "$1" in
    --force) FORCE=1; shift ;;
    --jobs|-j) [[ $# -ge 2 ]] || die "--jobs needs a value"; JOBS="$2"; shift 2 ;;
    --cuda-home) [[ $# -ge 2 ]] || die "--cuda-home needs a value"; CUDA_HOME="$2"; shift 2 ;;
    --nvcc) [[ $# -ge 2 ]] || die "--nvcc needs a value"; NVCC="$2"; shift 2 ;;
    --arch) [[ $# -ge 2 ]] || die "--arch needs a value"; ARCH="$2"; shift 2 ;;
    --build-dir) [[ $# -ge 2 ]] || die "--build-dir needs a value"; BUILD_DIR="$2"; shift 2 ;;
    --source-dir) [[ $# -ge 2 ]] || die "--source-dir needs a value"; SOURCE_DIR="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown option: $1 (try --help)" ;;
  esac
done
if [[ -z "$BUILD_DIR" ]]; then BUILD_DIR="$SOURCE_DIR/build"; fi

need git
need cmake
need tar
need curl
need sha256sum
need c++

if [[ -z "$NVCC" ]]; then
  if [[ -n "$CUDA_HOME" && -x "$CUDA_HOME/bin/nvcc" ]]; then
    NVCC="$CUDA_HOME/bin/nvcc"
  elif command -v nvcc >/dev/null 2>&1; then
    NVCC="$(command -v nvcc)"
  elif [[ -x /usr/local/cuda/bin/nvcc ]]; then
    NVCC=/usr/local/cuda/bin/nvcc
  elif [[ -x /opt/cuda/bin/nvcc ]]; then
    NVCC=/opt/cuda/bin/nvcc
  else
    die "nvcc not found. Install the CUDA toolkit or pass --cuda-home / --nvcc."
  fi
fi
[[ -x "$NVCC" ]] || die "nvcc is not executable: $NVCC"
if [[ -z "$CUDA_HOME" ]]; then
  CUDA_HOME="$(cd -- "$(dirname -- "$NVCC")/.." && pwd)"
fi

if ! [[ "$JOBS" =~ ^[0-9]+$ ]] || ((JOBS < 1)); then
  JOBS="$(nproc 2>/dev/null || echo 4)"
  if ((JOBS > 12)); then JOBS=12; fi
fi

if [[ -z "$ARCH" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '\r' | tr -d ' ' || true)"
    ARCH="${cap//./}"
  fi
  [[ -n "$ARCH" ]] || ARCH=86
fi
ARCH="${ARCH#sm_}"
ARCH="${ARCH//./}"
[[ "$ARCH" =~ ^[0-9]+$ ]] || die "invalid CUDA arch '$ARCH' (use e.g. 86)"
((ARCH >= 80)) || die "CUDA arch $ARCH is below 8.0; the kernels require RTX 30 series or newer"

echo "[build] root=$ROOT"
echo "[build] cuda=$CUDA_HOME arch=sm_$ARCH jobs=$JOBS"
echo "[build] source=$SOURCE_DIR build=$BUILD_DIR"

PATCH_DIR="$ROOT/patches"
for i in "${!PATCH_FILES[@]}"; do
  f="$PATCH_DIR/${PATCH_FILES[$i]}"
  [[ -f "$f" ]] || die "missing patch: $f"
  got="$(sha256sum "$f" | awk '{print $1}')"
  [[ "$got" == "${PATCH_SHAS[$i]}" ]] || die "SHA-256 mismatch for ${PATCH_FILES[$i]}: expected ${PATCH_SHAS[$i]}, got $got"
done

verify_patched_source() {
  local src="$1" entry name expected got
  for entry in "${CUDA_EXPECTED[@]}"; do
    name="${entry%%:*}"
    expected="${entry#*:}"
    [[ -f "$src/ggml/src/ggml-cuda/$name" ]] || die "patched file missing: ggml/src/ggml-cuda/$name"
    got="$(sha256sum "$src/ggml/src/ggml-cuda/$name" | awk '{print $1}')"
    [[ "$got" == "$expected" ]] || die "patched source mismatch: ggml/src/ggml-cuda/$name (expected $expected, got $got). Re-run with --force."
  done
}

SOURCE="$SOURCE_DIR"
PATCH_SUM="$(cat "$PATCH_DIR"/glimmer-turbo.patch "$PATCH_DIR"/glimmer-w8-attn.patch \
  "$PATCH_DIR"/glimmer-v030-longctx.patch "$PATCH_DIR"/glimmer-nothink-parser.patch \
  "$PATCH_DIR"/glimmer-v040-1m-concurrency-sm86.patch "$PATCH_DIR"/glimmer-v041-compact-mask-guards.patch \
  "$PATCH_DIR"/glimmer-v060-w8a8-hidraft-maskfree-swarm.patch "$PATCH_DIR"/glimmer-v070-zero-fallback.patch \
  "$PATCH_DIR"/glimmer-v070-srpf-sched.patch "$PATCH_DIR"/glimmer-v073-swa-donor-guard.patch \
  "$PATCH_DIR"/glimmer-cache-prefix.patch "$PATCH_DIR"/glimmer-v080-kv-rows-f16.patch \
  "$PATCH_DIR"/glimmer-v080-mmq-requant-q8.patch "$PATCH_DIR"/glimmer-v080-dflash-sched-fix.patch \
  "$PATCH_DIR"/glimmer-v080-spec-adapt.patch \
  "$PATCH_DIR"/glimmer-w8a8-direct-pack.patch \
  "$PATCH_DIR"/glimmer-sfx-long-prompt.patch \
  "$PATCH_DIR"/glimmer-restore-pp.patch | sha256sum | awk '{print $1}')"

need_extract=0
if ((FORCE)); then
  need_extract=1
elif [[ ! -d "$SOURCE" || ! -f "$SOURCE/src/llama-q4u.h" ]]; then
  need_extract=1
elif [[ ! -f "$SOURCE/.glimmer-linux-patches" || "$(cat "$SOURCE/.glimmer-linux-patches")" != "$PATCH_SUM" ]]; then
  need_extract=1
fi

if ((need_extract)); then
  DOWNLOADS="$ROOT/downloads"
  mkdir -p "$DOWNLOADS"
  tarball="$DOWNLOADS/llama.cpp-$LLAMA_COMMIT.tar.gz"
  if [[ ! -f "$tarball" || "$(sha256sum "$tarball" | awk '{print $1}')" != "$TARBALL_SHA" ]]; then
    echo "[build] downloading pinned llama.cpp source..."
    rm -f "$tarball.part"
    curl -fL --retry 5 --retry-delay 2 -o "$tarball.part" "$TARBALL_URL"
    got="$(sha256sum "$tarball.part" | awk '{print $1}')"
    [[ "$got" == "$TARBALL_SHA" ]] || die "llama.cpp tarball SHA-256 mismatch: expected $TARBALL_SHA, got $got"
    mv "$tarball.part" "$tarball"
  fi

  tmp="$ROOT/llama.cpp.tmp"
  rm -rf "$tmp"
  mkdir -p "$tmp"
  tar -xzf "$tarball" -C "$tmp" --strip-components=1
  git -C "$tmp" init -q
  git -C "$tmp" config core.autocrlf false

  echo "[build] applying ${#PATCH_FILES[@]} patches..."
  for p in "${PATCH_FILES[@]}"; do
    ws="--whitespace=nowarn"
    if [[ "$p" == glimmer-v060-* || "$p" == glimmer-v07* || "$p" == glimmer-cache-* || "$p" == glimmer-v080-* || "$p" == glimmer-w8a8-* || "$p" == glimmer-sfx-* || "$p" == glimmer-restore-* ]]; then ws="--whitespace=error-all"; fi
    (cd "$tmp" && git apply "$ws" "$PATCH_DIR/$p") || die "failed to apply $p"
  done
  verify_patched_source "$tmp"
  grep -q 'GLIMMER_RESTORE_PP' "$tmp/src/llama-context.cpp" || die "glimmer-restore-pp marker missing: src/llama-context.cpp"
  grep -q 'tree_plan_pending' "$tmp/src/llama-context.h" || die "glimmer-restore-pp marker missing: src/llama-context.h"
  printf '%s\n' "$PATCH_SUM" > "$tmp/.glimmer-linux-patches"

  # Refreshing the source tree must not delete an existing CMake build dir that
  # lives inside it (e.g. the default SOURCE_DIR/build shared with a Windows build).
  preserve_build=""
  build_abs="$(realpath -m -- "$BUILD_DIR" 2>/dev/null || printf '%s' "$BUILD_DIR")"
  source_abs="$(realpath -m -- "$SOURCE" 2>/dev/null || printf '%s' "$SOURCE")"
  if [[ -d "$BUILD_DIR" && "$build_abs" == "$source_abs"/* ]]; then
    preserve_build="$ROOT/.build-preserve.$$"
    rm -rf "$preserve_build"
    echo "[build] preserving build dir across source refresh: $BUILD_DIR"
    mv "$BUILD_DIR" "$preserve_build"
  fi
  rm -rf "$SOURCE"
  mv "$tmp" "$SOURCE"
  if [[ -n "$preserve_build" ]]; then
    mkdir -p "$(dirname -- "$BUILD_DIR")"
    mv "$preserve_build" "$BUILD_DIR"
  fi
  echo "[build] patched source ready and byte-identical to the Windows tree"
else
  echo "[build] patched source already present; verifying hashes..."
  verify_patched_source "$SOURCE"
  grep -q 'GLIMMER_RESTORE_PP' "$SOURCE/src/llama-context.cpp" || die "glimmer-restore-pp marker missing: src/llama-context.cpp"
  grep -q 'tree_plan_pending' "$SOURCE/src/llama-context.h" || die "glimmer-restore-pp marker missing: src/llama-context.h"
fi

mkdir -p "$BUILD_DIR"
LOG="$BUILD_DIR/build.log"
GENERATOR=()
if [[ -n "${CMAKE_GENERATOR:-}" ]]; then
  GENERATOR=(-G "$CMAKE_GENERATOR")
fi

CMAKE_ARGS=(
  -S "$SOURCE" -B "$BUILD_DIR" "${GENERATOR[@]}"
  -DCMAKE_BUILD_TYPE=Release
  -DGGML_NATIVE=OFF
  -DGGML_AVX512=OFF -DGGML_AVX512_VBMI=OFF -DGGML_AVX512_VNNI=OFF
  -DGGML_AVX512_BF16=OFF -DGGML_AVX_VNNI=OFF
  -DLLAMA_OPENSSL=OFF
  -DGGML_CUDA=ON
  -DCMAKE_CUDA_ARCHITECTURES="$ARCH"
  -DCMAKE_CUDA_COMPILER="$NVCC"
  -DCUDAToolkit_ROOT="$CUDA_HOME"
)

echo "[build] configuring (log: $LOG)..."
if ! cmake "${CMAKE_ARGS[@]}" >"$LOG" 2>&1; then
  tail -40 "$LOG" >&2
  die "cmake configure failed"
fi

echo "[build] compiling llama-server and llama-perplexity..."
if ! cmake --build "$BUILD_DIR" --target llama-server llama-perplexity -j "$JOBS" >>"$LOG" 2>&1; then
  grep -iE 'error|fatal' "$LOG" | tail -30 >&2 || true
  tail -30 "$LOG" >&2
  die "build failed"
fi

BIN="$BUILD_DIR/bin/llama-server"
[[ -x "$BIN" ]] || die "llama-server not found at $BIN"
"$BIN" --version
echo "[build] OK -> $BIN"
echo "[build] next: scripts/download_models.sh && scripts/start.sh"
