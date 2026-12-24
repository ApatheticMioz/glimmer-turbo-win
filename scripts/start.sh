#!/usr/bin/env bash
# Launch glimmer-turbo v0.6.0+ on Linux with Meta's recommended sampling
# (temperature 1.0, top_p 0.95, top_k 64, min_p 0.0), GPU VRAM-swap vision
# (--mmproj-vram-swap; pass --cpu-vision for --no-mmproj-offload), and the v0.6.0
# kernel/runtime defaults from scripts/start.ps1.
#
# Canonical 3-profile alignment (same models as glimmer-forge profiles):
#   Profile 1 (quality 1M):  Unsloth Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf (mode 1m)
#   Profile 2 (2M unified):  ISTA GSQ-RCO IQ3_XXS with -ot token_embd.weight=CPU (mode 2m)
#   Profile 3 (abliterated): Unbound INT4-Q4_K, optionally + Spellbreak F16 LoRA via --lora
# Modes (default: 1m):
#   1m       1,048,576 ctx, -np 8 -kvu, global q4_1/q4_1 + SWA q8_0/q8_0,
#            draft-n-parallel 8, spec-busy-max 0, SPEC_TREE_N=16
#   2m       2,097,152 ctx, -np 8 -kvu, global q4_1/q4_1 + SWA q4_1/q4_1,
#            -ot "token_embd.weight=CPU", reduced pinned host/cache and
#            --image-max-tokens 1024 for clean WDDM headroom (ISTA GSQ-RCO IQ3_XXS)
#   512k     524,288 ctx, -np 1, global q8_0/q8_0 + SWA q8_0/q8_0, SPEC_TREE_N=32
#   batch64  262,144 ctx, -np 64 -kvu, global q4_1/q4_1 + SWA q8_0/q8_0
#   batch128 524,288 ctx, -np 128 -kvu, global/SWA q4_1/q4_1, no drafter,
#            GLIMMER_HIDRAFT_HOST_MB=0
#   1m-q8k   1,048,576 ctx, -np 1, global q8_0/q4_1 + SWA q8_0/q8_0
#
# Usage:
#   scripts/start.sh [MODE] [options] [-- extra llama-server args]
# Run scripts/start.sh --help for options.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${GLIMMER_MODE:-1m}"
ModelsDir="${MODELS_DIR:-$ROOT/models}"
TargetModel="${TARGET_MODEL:-}"
DraftModel="${DRAFT_MODEL:-}"
MmprojModel="${MMPROJ_MODEL:-}"
BuildDir="${BUILD_DIR:-$ROOT/llama.cpp/build}"
Port="${PORT:-18020}"
ProxyPort="${PROXY_PORT:-0}"
Ctx=0
Np=0
DraftNp=""
SpecBusyMax=""
KvuOverride=""
OtOverride=""
OtSet=0
Gpu="${GLIMMER_GPU:-${CUDA_VISIBLE_DEVICES:-}}"
GpuVision=0
CpuVision=0
MinFreeMiB="${MIN_FREE_MIB:-1024}"
SkipGuard=0
Python="${PYTHON:-}"
CurrentDate="${CURRENT_DATE:-}"
Lora="${LORA:-}"
LoraScale="${LORA_SCALE:-1.0}"
Extra=()

die() { echo "error: $*" >&2; exit 1; }
warn() { echo "warning: $*" >&2; }

abs_file() {
  local p="$1"
  local d b
  d="$(cd -- "$(dirname -- "$p")" && pwd)"
  b="$(basename -- "$p")"
  printf '%s/%s' "$d" "$b"
}

usage() {
  cat <<'EOF'
Usage: scripts/start.sh [MODE] [options] [-- extra llama-server args]

Modes: 1m (default), 2m, 512k, batch64, batch128, 1m-q8k

Options:
  --models DIR         model directory (default: ./models, env MODELS_DIR)
  --model PATH         override target GGUF path (env TARGET_MODEL)
  --draft PATH         override drafter GGUF path or 'none' (env DRAFT_MODEL)
  --mmproj PATH        override mmproj GGUF path or 'none' (env MMPROJ_MODEL)
  --ot SPEC            tensor buffer override, or 'none' (env GLIMMER_OT; 2m default: token_embd.weight=CPU)
  --build-dir DIR      llama.cpp build directory (default: ./llama.cpp/build, env BUILD_DIR)
  --port N             server port (default: 18020, env PORT)
  --ctx N              override context size
  --np N               override parallel slots
  --draft-np N         override draft n-parallel (0 disables)
  --busy-max N         override spec-busy-max
  --kvu / --no-kvu     force unified KV pool on/off
  --gpu LIST           CUDA_VISIBLE_DEVICES value (e.g. 0 or 1)
  --cpu-vision         encode vision on CPU (--no-mmproj-offload)
  --gpu-vision         keep vision resident on GPU (no VRAM swap)
  --min-free-mib N     minimum free VRAM for the guard (default: 1024)
  --skip-guard         skip the free-VRAM and port-in-use checks
  --proxy-port N       also start the OpenAI/Anthropic compatibility proxy on N
  --python PATH        Python for the optional proxy
  --lora PATH          load a LoRA adapter (env LORA)
  --lora-scale F       LoRA strength (default: 1.0, env LORA_SCALE)
  --current-date DATE  YYYY-MM-DD used in the chat template (default: today)
  -h, --help           show this help

Environment values always win over script defaults, matching scripts/start.ps1.
EOF
}

is_uint() { [[ "$1" =~ ^[0-9]+$ ]]; }
need_arg() { [[ $# -ge 2 ]] || die "$1 needs a value"; }

while (($#)); do
  case "$1" in
    1m|2m|512k|batch64|batch128|1m-q8k) MODE="$1"; shift ;;
    --models|--models-dir) need_arg "$@"; ModelsDir="$2"; shift 2 ;;
    --model) need_arg "$@"; TargetModel="$2"; shift 2 ;;
    --draft) need_arg "$@"; DraftModel="$2"; shift 2 ;;
    --mmproj) need_arg "$@"; MmprojModel="$2"; shift 2 ;;
    --ot) need_arg "$@"; OtOverride="$2"; OtSet=1; shift 2 ;;
    --build-dir) need_arg "$@"; BuildDir="$2"; shift 2 ;;
    --port) need_arg "$@"; Port="$2"; shift 2 ;;
    --ctx) need_arg "$@"; Ctx="$2"; shift 2 ;;
    --np) need_arg "$@"; Np="$2"; shift 2 ;;
    --draft-np) need_arg "$@"; DraftNp="$2"; shift 2 ;;
    --busy-max) need_arg "$@"; SpecBusyMax="$2"; shift 2 ;;
    --kvu) KvuOverride=1; shift ;;
    --no-kvu) KvuOverride=0; shift ;;
    --gpu) need_arg "$@"; Gpu="$2"; shift 2 ;;
    --cpu-vision) CpuVision=1; shift ;;
    --gpu-vision) GpuVision=1; shift ;;
    --min-free-mib) need_arg "$@"; MinFreeMiB="$2"; shift 2 ;;
    --skip-guard|--no-guard) SkipGuard=1; shift ;;
    --proxy-port) need_arg "$@"; ProxyPort="$2"; shift 2 ;;
    --python) need_arg "$@"; Python="$2"; shift 2 ;;
    --lora) need_arg "$@"; Lora="$2"; shift 2 ;;
    --lora-scale) need_arg "$@"; LoraScale="$2"; shift 2 ;;
    --current-date) need_arg "$@"; CurrentDate="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    --) shift; Extra+=("$@"); break ;;
    -*) die "unknown option: $1 (try --help)" ;;
    *) die "unknown mode or argument: $1 (try --help)" ;;
  esac
done

case "$MODE" in
  1m)        preset_ctx=1048576; preset_np=8;   preset_kvu=1; preset_ctk=q4_1; preset_ctv=q4_1; preset_ctks=q8_0; preset_ctvs=q8_0; preset_draft=1; preset_tree=16; preset_draft_np=8; preset_busy=0; preset_ot=""; preset_hidraft_mb=2048; preset_pinned_cache_mb=2048; preset_cache_ram=4096; preset_img_max_tokens=4096; preset_prefill_batch=512; preset_w8a8_budget=384 ;;
  2m)        preset_ctx=2097152; preset_np=8;   preset_kvu=1; preset_ctk=q4_1; preset_ctv=q4_1; preset_ctks=q4_1; preset_ctvs=q4_1; preset_draft=1; preset_tree=16; preset_draft_np=8; preset_busy=0; preset_ot="token_embd.weight=CPU"; preset_hidraft_mb=1024; preset_pinned_cache_mb=1024; preset_cache_ram=2048; preset_img_max_tokens=1024; preset_prefill_batch=256; preset_w8a8_budget=256 ;;
  512k)      preset_ctx=524288;  preset_np=1;   preset_kvu=0; preset_ctk=q8_0; preset_ctv=q8_0; preset_ctks=q8_0; preset_ctvs=q8_0; preset_draft=1; preset_tree=32; preset_draft_np=0; preset_busy=0; preset_ot=""; preset_hidraft_mb=2048; preset_pinned_cache_mb=2048; preset_cache_ram=4096; preset_img_max_tokens=4096; preset_prefill_batch=""; preset_w8a8_budget=384 ;;
  batch64)   preset_ctx=262144;  preset_np=64;  preset_kvu=1; preset_ctk=q4_1; preset_ctv=q4_1; preset_ctks=q8_0; preset_ctvs=q8_0; preset_draft=1; preset_tree=16; preset_draft_np=4; preset_busy=2; preset_ot=""; preset_hidraft_mb=2048; preset_pinned_cache_mb=2048; preset_cache_ram=4096; preset_img_max_tokens=4096; preset_prefill_batch=""; preset_w8a8_budget=384 ;;
  batch128)  preset_ctx=524288;  preset_np=128; preset_kvu=1; preset_ctk=q4_1; preset_ctv=q4_1; preset_ctks=q4_1; preset_ctvs=q4_1; preset_draft=0; preset_tree=""; preset_draft_np=0; preset_busy=0; preset_ot=""; preset_hidraft_mb=0; preset_pinned_cache_mb=2048; preset_cache_ram=4096; preset_img_max_tokens=4096; preset_prefill_batch=""; preset_w8a8_budget=384 ;;
  1m-q8k)    preset_ctx=1048576; preset_np=1;   preset_kvu=0; preset_ctk=q8_0; preset_ctv=q4_1; preset_ctks=q8_0; preset_ctvs=q8_0; preset_draft=1; preset_tree=16; preset_draft_np=0; preset_busy=0; preset_ot=""; preset_hidraft_mb=2048; preset_pinned_cache_mb=2048; preset_cache_ram=4096; preset_img_max_tokens=4096; preset_prefill_batch=""; preset_w8a8_budget=384 ;;
  *) die "unknown mode '$MODE' (expected 1m, 2m, 512k, batch64, batch128 or 1m-q8k)" ;;
esac

((CpuVision + GpuVision <= 1)) || die "--cpu-vision and --gpu-vision are mutually exclusive"
for pair in "port:$Port" "ctx:$Ctx" "np:$Np" \
            "proxy-port:$ProxyPort" "min-free-mib:$MinFreeMiB"; do
  name="${pair%%:*}"; val="${pair#*:}"
  is_uint "$val" || die "--$name must be a non-negative integer, got '$val'"
done
if [[ -n "$DraftNp" ]]; then is_uint "$DraftNp" || die "--draft-np must be a non-negative integer"; fi
if [[ -n "$SpecBusyMax" ]]; then is_uint "$SpecBusyMax" || die "--busy-max must be a non-negative integer"; fi
((Port >= 1 && Port <= 65535)) || die "--port must be 1..65535"
((ProxyPort == 0 || (ProxyPort >= 1 && ProxyPort <= 65535))) || die "--proxy-port must be 0 or 1..65535"
((Ctx == 0 || Ctx >= 1)) || die "--ctx must be positive"
((Np == 0 || Np >= 1)) || die "--np must be positive"
((MinFreeMiB >= 0)) || die "--min-free-mib must be non-negative"

if ((Ctx == 0)); then Ctx=$preset_ctx; fi
if ((Np == 0)); then Np=$preset_np; fi
if [[ -z "$DraftNp" ]]; then DraftNp=$preset_draft_np; fi
if [[ -z "$SpecBusyMax" ]]; then SpecBusyMax=$preset_busy; fi
hasDraft=$preset_draft
useKvu=$preset_kvu
if [[ -n "$KvuOverride" ]]; then useKvu=$KvuOverride; fi

if ((OtSet)); then
  otSpec="$OtOverride"
elif [[ -n "${GLIMMER_OT:-}" ]]; then
  otSpec="$GLIMMER_OT"
else
  otSpec="$preset_ot"
fi
if [[ "$otSpec" == "none" ]]; then otSpec=""; fi

Bin="$BuildDir/bin/llama-server"
Target="${TargetModel:-$ModelsDir/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}"
Draft="${DraftModel:-$ModelsDir/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}"
Mmproj="${MmprojModel:-$ModelsDir/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf}"
Template="$ROOT/config/glimmer-compat.jinja"

if [[ "$Draft" == "none" ]]; then hasDraft=0; fi
hasMmproj=1
if [[ "$Mmproj" == "none" ]]; then hasMmproj=0; fi

[[ -x "$Bin" ]] || die "missing $Bin; run scripts/build.sh first"
[[ -f "$Target" ]] || die "missing $Target; run scripts/download_models.sh first"
[[ -f "$Template" ]] || die "missing $Template"
if ((hasMmproj)); then
  [[ -f "$Mmproj" ]] || die "missing $Mmproj; run scripts/download_models.sh first"
fi
if ((hasDraft)); then
  [[ -f "$Draft" ]] || die "missing $Draft; run scripts/download_models.sh first"
fi

Bin="$(abs_file "$Bin")"
Target="$(abs_file "$Target")"
Template="$(abs_file "$Template")"
if ((hasMmproj)); then Mmproj="$(abs_file "$Mmproj")"; fi
if ((hasDraft)); then Draft="$(abs_file "$Draft")"; fi

if [[ -n "$Gpu" ]]; then export CUDA_VISIBLE_DEVICES="$Gpu"; fi
cudaVisible="${CUDA_VISIBLE_DEVICES:-}"
visibleTokens=()
visibleGpu=""
if [[ -n "$cudaVisible" ]]; then
  IFS=',' read -r -a visibleTokens <<< "$cudaVisible"
  for tok in "${visibleTokens[@]}"; do
    tok="${tok//[[:space:]]/}"
    if [[ -n "$tok" && "$tok" != "-1" ]]; then visibleGpu="$tok"; break; fi
  done
fi
if [[ "$visibleGpu" =~ ^[0-9]+$ && -z "${CUDA_DEVICE_ORDER:-}" ]]; then
  export CUDA_DEVICE_ORDER=PCI_BUS_ID
fi

port_in_use() {
  local p="$1"
  if command -v ss >/dev/null 2>&1; then
    [[ -n "$(ss -ltnH "sport = :$p" 2>/dev/null || true)" ]]
    return
  fi
  if command -v python3 >/dev/null 2>&1; then
    python3 - "$p" <<'PY' >/dev/null 2>&1
import socket, sys
try:
    socket.create_connection(("127.0.0.1", int(sys.argv[1])), timeout=0.25).close()
except OSError:
    sys.exit(1)
PY
    return
  fi
  return 1
}

if ((!SkipGuard)); then
  if [[ -n "$cudaVisible" && -z "$visibleGpu" ]]; then
    warn "CUDA_VISIBLE_DEVICES='$cudaVisible' exposes no GPU; skipping nvidia-smi VRAM guard."
  elif command -v nvidia-smi >/dev/null 2>&1; then
    smiArgs=(--query-gpu=memory.free --format=csv,noheader,nounits)
    if [[ -n "$visibleGpu" ]]; then smiArgs+=(--id="$visibleGpu"); fi
    if ((${#visibleTokens[@]} > 1)); then
      warn "multiple visible GPUs; VRAM guard checks only the first listed card '$visibleGpu'."
    fi
    free="$(nvidia-smi "${smiArgs[@]}" 2>/dev/null | tr -d '\r' | awk 'NF && $0 ~ /^[0-9]+$/ {print $1; exit}')"
    [[ -n "$free" ]] || die "nvidia-smi returned no free-VRAM value for GPU '${visibleGpu:-default}'"
    ((free >= MinFreeMiB)) || die "only $free MiB free VRAM; need >= $MinFreeMiB MiB (close other GPU apps or pass --skip-guard / lower --min-free-mib)"
  else
    die "nvidia-smi not found; install the NVIDIA driver or pass --skip-guard"
  fi
  for p in "$Port" "$ProxyPort"; do
    ((p > 0)) || continue
    if port_in_use "$p"; then die "port $p is already in use"; fi
  done
fi

# v0.6.0 kernel/runtime env defaults (existing env values win).
: "${GLIMMER_Q8_ATTN:=1}"
: "${GLIMMER_Q8_SWA_PREFILL:=1}"
: "${GLIMMER_MASK_FREE:=1}"
: "${GLIMMER_MASKFREE_SKIP:=auto}"
: "${GLIMMER_TREE_MASK_FREE:=1}"
: "${GLIMMER_U4_S8:=1}"
: "${GLIMMER_U4_P2:=0}"
: "${GLIMMER_S1_ATTN:=1}"
: "${GLIMMER_CASCADE_ATTN:=1}"
: "${GLIMMER_W16_DBUF:=0}"
: "${GLIMMER_W16_TARGET82:=1}"
: "${GLIMMER_PREFILL_W8A8_MIN_M:=768}"
: "${GLIMMER_PREFILL_W8A8_BUDGET_MB:=$preset_w8a8_budget}"
: "${GLIMMER_W8A8_PAIR_DEQUANT:=1}"
: "${GLIMMER_W8A8_FUSE_DOWN:=1}"
: "${GLIMMER_PREFILL_PARTS_MB:=96}"
if ((hasDraft)); then
  : "${GLIMMER_HIDRAFT:=1}"
  : "${GLIMMER_HIDRAFT_HOST_MB:=$preset_hidraft_mb}"
else
  : "${GLIMMER_HIDRAFT:=0}"
  : "${GLIMMER_HIDRAFT_HOST_MB:=0}"
fi
: "${GLIMMER_PINNED_CACHE_MB:=$preset_pinned_cache_mb}"
if [[ -n "$preset_tree" ]]; then : "${SPEC_TREE_N:=$preset_tree}"; fi
: "${SPEC_TREE_GROW:=0.01,0.5,0.8}"
: "${SPEC_TREE_SFX:=1}"
: "${LLAMA_ARG_BATCH:=2048}"
export GLIMMER_Q8_ATTN GLIMMER_Q8_SWA_PREFILL GLIMMER_MASK_FREE GLIMMER_MASKFREE_SKIP
export GLIMMER_TREE_MASK_FREE GLIMMER_U4_S8 GLIMMER_U4_P2 GLIMMER_S1_ATTN
export GLIMMER_CASCADE_ATTN GLIMMER_W16_DBUF GLIMMER_W16_TARGET82
export GLIMMER_PREFILL_W8A8_MIN_M GLIMMER_PREFILL_W8A8_BUDGET_MB GLIMMER_W8A8_PAIR_DEQUANT
export GLIMMER_W8A8_FUSE_DOWN GLIMMER_PREFILL_PARTS_MB GLIMMER_HIDRAFT
export GLIMMER_HIDRAFT_HOST_MB GLIMMER_PINNED_CACHE_MB
export SPEC_TREE_GROW SPEC_TREE_SFX LLAMA_ARG_BATCH
if [[ -n "${SPEC_TREE_N:-}" ]]; then export SPEC_TREE_N; fi
export PATH="$(dirname "$Bin"):$PATH"

if [[ -z "$CurrentDate" ]]; then CurrentDate="$(date +%F)"; fi
[[ "$CurrentDate" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]] || die "--current-date must be YYYY-MM-DD"
export LLAMA_ARG_CHAT_TEMPLATE_KWARGS="{\"current_date\":\"$CurrentDate\"}"

if [[ -n "$Lora" ]]; then
  [[ -f "$Lora" ]] || die "missing LoRA adapter file: $Lora"
  [[ "$LoraScale" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)$ ]] || die "--lora-scale must be a positive number"
  awk -v x="$LoraScale" 'BEGIN { exit !(x + 0 > 0) }' || die "--lora-scale must be a positive number"
  Lora="$(abs_file "$Lora")"
fi

args=(
  -m "$Target"
  -ngl 999 -fa on -np "$Np" -c "$Ctx"
  -b "$LLAMA_ARG_BATCH" -ub "$LLAMA_ARG_BATCH"
  -ctk "$preset_ctk" -ctv "$preset_ctv"
  --cache-type-k-swa "$preset_ctks" --cache-type-v-swa "$preset_ctvs"
  --cache-ram "$preset_cache_ram" -t 4 --poll 0
)
if ((hasMmproj)); then args+=(--mmproj "$Mmproj" --image-max-tokens "$preset_img_max_tokens"); fi
if [[ -n "$otSpec" ]]; then args+=(-ot "$otSpec"); fi
if [[ -n "$preset_prefill_batch" ]]; then args+=(--prefill-batch-size "$preset_prefill_batch"); fi
if ((hasDraft)); then
  args+=(--model-draft "$Draft" -ngld 999 --spec-type draft-dflash --spec-draft-n-max 15)
  if ((DraftNp > 0)); then args+=(--spec-draft-n-parallel "$DraftNp"); fi
  if ((SpecBusyMax >= 0)); then args+=(--spec-busy-max "$SpecBusyMax"); fi
fi
args+=(
  --jinja --chat-template-file "$Template"
  --temp 1.0 --top-p 0.95 --top-k 64 --min-p 0.0
  --host 127.0.0.1 --port "$Port" --alias muse-glimmer-1.5-30b
)
if ((hasMmproj)); then
  if ((CpuVision)); then
    args+=(--no-mmproj-offload)
  elif ((!GpuVision)); then
    args+=(--mmproj-vram-swap)
  fi
fi
if ((useKvu)); then args+=(-kvu); fi
if ((Np > 1 && !useKvu)); then
  warn "Np > 1 without -kvu splits context per slot and disables fast tree drafting; pass --kvu for a shared pool."
fi
if [[ -n "$Lora" ]]; then
  args+=(--lora-scaled "$(basename "$Lora"):$LoraScale")
fi
if ((${#Extra[@]} > 0)); then
  args+=("${Extra[@]}")
fi

proxy_pid=""
cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  if [[ -n "$proxy_pid" ]] && kill -0 "$proxy_pid" 2>/dev/null; then
    kill "$proxy_pid" 2>/dev/null || true
    wait "$proxy_pid" 2>/dev/null || true
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM

if ((ProxyPort > 0)); then
  if [[ -z "$Python" ]]; then
    if [[ -x "$ROOT/.venv-proxy/bin/python" ]]; then
      Python="$ROOT/.venv-proxy/bin/python"
    elif command -v python3 >/dev/null 2>&1; then
      Python="$(command -v python3)"
    elif command -v python >/dev/null 2>&1; then
      Python="$(command -v python)"
    fi
  fi
  [[ -n "$Python" && -x "$Python" ]] || die "--proxy-port set but Python not found; pass --python PATH or install Python 3.10+"
  proxyScript="$ROOT/proxy/anthropic_compat_proxy.py"
  [[ -f "$proxyScript" ]] || die "missing $proxyScript"
  "$Python" -u "$proxyScript" --upstream "http://127.0.0.1:$Port" --host 127.0.0.1 --port "$ProxyPort" &
  proxy_pid=$!
  sleep 1.5
  if ! kill -0 "$proxy_pid" 2>/dev/null; then
    set +e
    wait "$proxy_pid"
    prc=$?
    set -e
    proxy_pid=""
    die "proxy exited ($prc); install dependencies: $Python -m pip install -r proxy/requirements.txt"
  fi
  echo "[glimmer-turbo] compatibility proxy http://127.0.0.1:$ProxyPort -> upstream http://127.0.0.1:$Port"
fi

loraNote=""
if [[ -n "$Lora" ]]; then loraNote="  lora=$(basename "$Lora"):$LoraScale"; fi
otNote=""
if [[ -n "$otSpec" ]]; then otNote="  ot=$otSpec"; fi
gpuNote=""
if [[ -n "$visibleGpu" ]]; then gpuNote="  gpu=$visibleGpu"; fi
echo "[glimmer-turbo] http://127.0.0.1:$Port/v1  model=muse-glimmer-1.5-30b  mode=$MODE  ctx=$Ctx  kv=$preset_ctk/$preset_ctv  swa=$preset_ctks/$preset_ctvs  np=$Np  kvu=$useKvu  draft=$hasDraft  draft_np=$DraftNp  busy_max=$SpecBusyMax  gpu_vision=$GpuVision  tree_n=${SPEC_TREE_N:-}$otNote$gpuNote$loraNote"

rc=0
if [[ -n "$Lora" ]]; then
  (cd "$(dirname "$Lora")" && exec "$Bin" "${args[@]}") || rc=$?
else
  "$Bin" "${args[@]}" || rc=$?
fi
exit "$rc"
