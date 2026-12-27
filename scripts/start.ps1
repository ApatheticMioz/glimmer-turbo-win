#requires -Version 5.1
<#
  Launch glimmer-turbo v0.7.2 on Windows with Meta's recommended sampling
  (temperature 1.0, top_p 0.95, top_k 64, min_p 0.0), GPU VRAM-swap vision
  (--mmproj-vram-swap; pass -CpuVision for --no-mmproj-offload), and the v0.6.0
  lossless kernels: W8A8 prefill (WHT-256 paired 48-reg dequant + fused SwiGLU->down),
  HiDraft (2 GiB pinned host), Mask-Free Tree Attention, ZE + SuffixDrafterV5 M=32,
  Cascade S1 + Swarm prompt sharing, Sarathi chunked prefill (--prefill-batch-size 1024),
  and Win11-friendly host footprint (-t 4 --poll 0, 2+2 GiB pinned RAM).
  Existing env values always win over the defaults set below.
  Canonical 3-profile alignment (same models as glimmer-forge profiles):
    Profile 1 (quality 1M):  Unsloth Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf (Mode 1m)
    Profile 2 (2M unified):  ISTA GSQ-RCO IQ3_XXS with -ot token_embd.weight=CPU (Mode 2m)
    Profile 3 (abliterated): Unbound INT4-Q4_K, optionally + Spellbreak F16 LoRA via -Lora
  Modes (default: 1m):
    1m       - 1,048,576 ctx, -np 8 -kvu, global q4_1/q4_1 + SWA q8_0/q8_0,
               draft-n-parallel 8, spec-busy-max 0 (dynamic K(B)), SPEC_TREE_N=16 (default)
    2m       - 2,097,152 ctx, -np 8 -kvu, global q4_1/q4_1 + SWA q4_1/q4_1,
               -ot "token_embd.weight=CPU", reduced pinned host/cache footprint and
               --image-max-tokens 1024 for >=1.5 GiB WDDM headroom (ISTA GSQ-RCO IQ3_XXS)
    512k     - 524,288 ctx, -np 1, global q8_0/q8_0 + SWA q8_0/q8_0,
               SPEC_TREE_N=32 (max single-stream q8_0 global KV)
    batch64  - 262,144 ctx, -np 64 -kvu, global q4_1/q4_1 + SWA q8_0/q8_0,
               draft-n-parallel 4, spec-busy-max 2, SPEC_TREE_N=16
    batch128 - 524,288 ctx, -np 128 -kvu, global q4_1/q4_1 + SWA q4_1/q4_1,
               no draft, GLIMMER_HIDRAFT_HOST_MB=0 (1,243 t/s @ N=128 with >4 GiB free)
    1m-q8k   - 1,048,576 ctx, -np 1, global q8_0/q4_1 + SWA q8_0/q8_0,
               SPEC_TREE_N=16
  Overrides: -Np, -DraftNp, -SpecBusyMax, -Kvu, -Port, -Ctx, -ModelPath, -DraftPath, -MmprojPath, -Ot.
  Optionally starts the mixed OpenAI/Anthropic compatibility proxy.
  -CurrentDate pins the template's current_date (default: launch date) so the
  prompt cache survives midnight; pass a fixed value for reproducible hashes.
  -Gpu picks the card on a multi-GPU machine (nvidia-smi index or GPU UUID); it sets
  CUDA_VISIBLE_DEVICES, and the free-VRAM guard checks that card. A comma list checks
  the first listed card; -1 exposes no GPU and skips the nvidia-smi guard.
  -Lora / -LoraScale load a LoRA adapter with a strength. llama-server splits FILE:SCALE at the
  first colon, so the adapter is passed by name from its own folder (other paths are absolute).
#>
param(
    [string]$ModelsDir = '',
    [string]$ModelPath = '',
    [string]$DraftPath = '',
    [string]$MmprojPath = '',
    [string]$BuildDir = '',
    [int]$Port = 18020,
    [int]$ProxyPort = 0,
    [ValidateSet('1m', '2m', '512k', 'batch64', 'batch128', '1m-q8k')]
    [string]$Mode = '1m',
    [int]$Ctx = 0,
    [int]$Np = 0,
    [int]$DraftNp = -1,
    [int]$SpecBusyMax = -1,
    [switch]$Kvu,
    [string]$Ot = '',
    [switch]$GpuVision,
    [switch]$CpuVision,
    [int]$MinFreeMiB = 1024,
    [switch]$SkipGuard,
    [string]$Python = '',
    [string]$CurrentDate = '',
    [string]$Gpu = '',
    [string]$Lora = '',
    [double]$LoraScale = 1.0,
    [Parameter(ValueFromRemainingArguments = $true)] [string[]]$Extra
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
if (-not $ModelsDir) { $ModelsDir = Join-Path $Root 'models' }
if (-not $BuildDir) { $BuildDir = Join-Path $Root 'llama.cpp\build' }
if (-not $ModelPath) { $ModelPath = $env:TARGET_MODEL }
if (-not $DraftPath) { $DraftPath = $env:DRAFT_MODEL }
if (-not $MmprojPath) { $MmprojPath = $env:MMPROJ_MODEL }
$Bin = Join-Path $BuildDir 'bin'
$Exe = Join-Path $Bin 'llama-server.exe'
$Target = if ($ModelPath) { $ModelPath } else { Join-Path $ModelsDir 'Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf' }
$Draft = if ($DraftPath) { $DraftPath } else { Join-Path $ModelsDir 'dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf' }
$Mmproj = if ($MmprojPath) { $MmprojPath } else { Join-Path $ModelsDir 'mmproj-Muse-Glimmer-1.5-30B-INT4.gguf' }
$Template = Join-Path $Root 'config\glimmer-compat.jinja'

# Per-mode presets (ctx, np, kvu, global/SWA KV types, draft concurrency, tree).
$preset = @{}
switch ($Mode) {
    '1m' {
        $preset = @{ Ctx = 1048576; Np = 8; Kvu = $true; Ctk = 'q4_1'; Ctv = 'q4_1'; Ctks = 'q8_0'; Ctvs = 'q8_0'; Draft = $true; TreeN = '16'; DraftNp = 8; Busy = 0; Ot = ''; HidraftMb = '2048'; PinnedCacheMb = '2048'; CacheRam = '4096'; ImgMaxTokens = '4096'; PrefillBatch = '1024'; W8a8BudgetMb = '384' }
    }
    '2m' {
        $preset = @{ Ctx = 2097152; Np = 8; Kvu = $true; Ctk = 'q4_1'; Ctv = 'q4_1'; Ctks = 'q4_1'; Ctvs = 'q4_1'; Draft = $true; TreeN = '16'; DraftNp = 8; Busy = 0; Ot = 'token_embd.weight=CPU'; HidraftMb = '1024'; PinnedCacheMb = '1024'; CacheRam = '2048'; ImgMaxTokens = '1024'; PrefillBatch = '1024'; W8a8BudgetMb = '256' }
    }
    '512k' {
        $preset = @{ Ctx = 524288; Np = 1; Kvu = $false; Ctk = 'q8_0'; Ctv = 'q8_0'; Ctks = 'q8_0'; Ctvs = 'q8_0'; Draft = $true; TreeN = '32'; DraftNp = 0; Busy = 0; Ot = ''; HidraftMb = '2048'; PinnedCacheMb = '2048'; CacheRam = '4096'; ImgMaxTokens = '4096'; PrefillBatch = ''; W8a8BudgetMb = '384' }
    }
    'batch64' {
        $preset = @{ Ctx = 262144; Np = 64; Kvu = $true; Ctk = 'q4_1'; Ctv = 'q4_1'; Ctks = 'q8_0'; Ctvs = 'q8_0'; Draft = $true; TreeN = '16'; DraftNp = 4; Busy = 2; Ot = ''; HidraftMb = '2048'; PinnedCacheMb = '2048'; CacheRam = '4096'; ImgMaxTokens = '4096'; PrefillBatch = ''; W8a8BudgetMb = '384' }
    }
    'batch128' {
        $preset = @{ Ctx = 524288; Np = 128; Kvu = $true; Ctk = 'q4_1'; Ctv = 'q4_1'; Ctks = 'q4_1'; Ctvs = 'q4_1'; Draft = $false; TreeN = ''; DraftNp = 0; Busy = 0; Ot = ''; HidraftMb = '0'; PinnedCacheMb = '2048'; CacheRam = '4096'; ImgMaxTokens = '4096'; PrefillBatch = ''; W8a8BudgetMb = '384' }
    }
    '1m-q8k' {
        $preset = @{ Ctx = 1048576; Np = 1; Kvu = $false; Ctk = 'q8_0'; Ctv = 'q4_1'; Ctks = 'q8_0'; Ctvs = 'q8_0'; Draft = $true; TreeN = '16'; DraftNp = 0; Busy = 0; Ot = ''; HidraftMb = '2048'; PinnedCacheMb = '2048'; CacheRam = '4096'; ImgMaxTokens = '4096'; PrefillBatch = ''; W8a8BudgetMb = '384' }
    }
}
$ctk = $preset.Ctk
$ctv = $preset.Ctv
$ctks = $preset.Ctks
$ctvs = $preset.Ctvs
$hasDraft = $preset.Draft
if ($Draft -eq 'none') { $hasDraft = $false }
$hasMmproj = $Mmproj -ne 'none'
if ($Ctx -le 0) { $Ctx = $preset.Ctx }
if ($Np -le 0) { $Np = $preset.Np }
$useKvu = $preset.Kvu
if ($PSBoundParameters.ContainsKey('Kvu')) { $useKvu = [bool]$Kvu }
if ($DraftNp -lt 0) { $DraftNp = $preset.DraftNp }
if ($SpecBusyMax -lt 0) { $SpecBusyMax = $preset.Busy }
$otSpec = if ($PSBoundParameters.ContainsKey('Ot')) { $Ot } elseif ($env:GLIMMER_OT) { $env:GLIMMER_OT } else { [string]$preset.Ot }
if ($otSpec -eq 'none') { $otSpec = '' }

if ($CpuVision -and $GpuVision) { throw '-CpuVision and -GpuVision are mutually exclusive' }
$required = @($Exe, $Target, $Template)
if ($hasMmproj) { $required += $Mmproj }
if ($hasDraft) { $required += $Draft }
foreach ($f in $required) {
    if (-not (Test-Path -LiteralPath $f -PathType Leaf)) { throw "missing required file: $f (run scripts\build.ps1 and scripts\download_models.ps1)" }
}
# Absolute paths, so changing into the LoRA folder below cannot break them.
# $Draft is resolved only when the selected mode uses a drafter (batch128 / -DraftPath none has none).
if ($hasMmproj) {
    $Exe, $Target, $Mmproj, $Template = @($Exe, $Target, $Mmproj, $Template) | ForEach-Object { (Resolve-Path -LiteralPath $_).Path }
} else {
    $Exe, $Target, $Template = @($Exe, $Target, $Template) | ForEach-Object { (Resolve-Path -LiteralPath $_).Path }
}
if ($hasDraft) { $Draft = (Resolve-Path -LiteralPath $Draft).Path }
if ([double]::IsNaN($LoraScale) -or [double]::IsInfinity($LoraScale) -or $LoraScale -le 0) {
    throw '-LoraScale must be a finite positive number'
}
if ($Lora) {
    if (-not (Test-Path -LiteralPath $Lora -PathType Leaf)) { throw "missing LoRA adapter file: $Lora" }
    $Lora = (Resolve-Path -LiteralPath $Lora).Path
}
if ($Gpu) { $env:CUDA_VISIBLE_DEVICES = $Gpu }
$cudaVisible = "$env:CUDA_VISIBLE_DEVICES"
$visibleTokens = @($cudaVisible.Split(',') | ForEach-Object { $_.Trim() } | Where-Object { $_ -and $_ -ne '-1' })
$visibleGpu = if ($visibleTokens.Count -gt 0) { $visibleTokens[0] } else { '' }
# CUDA numbers cards fastest first by default; nvidia-smi numbers them by PCI bus. Make an index mean the same card in both.
if ($visibleGpu -match '^\d+$' -and -not $env:CUDA_DEVICE_ORDER) { $env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID' }
# Ensure CUDA runtime DLLs sit beside the executable (important for prebuilt releases).
$missingCuda = @('cublas64_*.dll','cublasLt64_*.dll','cudart64_*.dll') | Where-Object {
    -not (Get-ChildItem $Bin -Filter $_ -ErrorAction SilentlyContinue)
}
if ($missingCuda) {
    $cudaCands = @($env:CUDA_PATH, $env:CUDA_HOME, 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1') | Where-Object { $_ }
    $foundDlls = $false
    foreach ($c in $cudaCands) {
        foreach ($sub in @('bin\x64','bin')) {
            $d = Join-Path $c $sub
            if (Test-Path $d) {
                $dlls = Get-ChildItem -Path (Join-Path $d '*') -Include cublas64_*.dll,cublasLt64_*.dll,cudart64_*.dll -File -ErrorAction SilentlyContinue
                if ($dlls) {
                    $dlls | ForEach-Object { Copy-Item $_.FullName (Join-Path $Bin $_.Name) -Force }
                    $foundDlls = $true
                }
            }
        }
        if ($foundDlls) { break }
    }
    if (-not $foundDlls) { throw 'CUDA runtime DLLs (cublas/cublasLt/cudart) missing beside llama-server.exe and no CUDA Toolkit found; install CUDA 12.8+, extract cuda131-runtime-dlls-win-x64.zip beside llama-server.exe, or run scripts\build.ps1.' }
}
if (-not $SkipGuard) {
    if ($cudaVisible -and -not $visibleGpu) {
        Write-Warning "CUDA_VISIBLE_DEVICES='$cudaVisible' exposes no GPU; skipping nvidia-smi VRAM guard."
    } else {
        $smiArgs = @('--query-gpu=memory.free', '--format=csv,noheader,nounits')
        if ($visibleGpu) { $smiArgs += "--id=$visibleGpu" }
        if ($visibleTokens.Count -gt 1) { Write-Warning "multiple visible GPUs; VRAM guard checks only the first listed card '$visibleGpu'." }
        $freeRows = @(& nvidia-smi @smiArgs | ForEach-Object { $_.Trim() } | Where-Object { $_ -match '^\d+$' })
        if (-not $freeRows) { throw "nvidia-smi returned no free-VRAM value for GPU '$visibleGpu'" }
        $free = [int]$freeRows[0]
        if ($free -lt $MinFreeMiB) { throw "only $free MiB free VRAM; need >= $MinFreeMiB MiB (close other GPU apps or pass -SkipGuard / lower -MinFreeMiB)" }
    }
    foreach ($p in @($Port, $ProxyPort) | Where-Object { $_ -gt 0 }) {
        if (Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue) { throw "port $p is already in use" }
    }
}

# v0.6.0 kernel/runtime env defaults (existing env values win; Win11-friendly 2+2 GiB pinned RAM).
$env:GLIMMER_Q8_ATTN = if ($env:GLIMMER_Q8_ATTN) { $env:GLIMMER_Q8_ATTN } else { '1' }
$env:GLIMMER_Q8_SWA_PREFILL = if ($env:GLIMMER_Q8_SWA_PREFILL) { $env:GLIMMER_Q8_SWA_PREFILL } else { '1' }
$env:GLIMMER_MASK_FREE = if ($env:GLIMMER_MASK_FREE) { $env:GLIMMER_MASK_FREE } else { '1' }
$env:GLIMMER_MASKFREE_SKIP = if ($env:GLIMMER_MASKFREE_SKIP) { $env:GLIMMER_MASKFREE_SKIP } else { 'auto' }
$env:GLIMMER_TREE_MASK_FREE = if ($env:GLIMMER_TREE_MASK_FREE) { $env:GLIMMER_TREE_MASK_FREE } else { '1' }
$env:GLIMMER_U4_S8 = if ($env:GLIMMER_U4_S8) { $env:GLIMMER_U4_S8 } else { '1' }
$env:GLIMMER_U4_P2 = if ($env:GLIMMER_U4_P2) { $env:GLIMMER_U4_P2 } else { '0' }
$env:GLIMMER_S1_ATTN = if ($env:GLIMMER_S1_ATTN) { $env:GLIMMER_S1_ATTN } else { '1' }
$env:GLIMMER_CASCADE_ATTN = if ($env:GLIMMER_CASCADE_ATTN) { $env:GLIMMER_CASCADE_ATTN } else { '1' }
$env:GLIMMER_W16_DBUF = if ($env:GLIMMER_W16_DBUF) { $env:GLIMMER_W16_DBUF } else { '0' }
$env:GLIMMER_W16_TARGET82 = if ($env:GLIMMER_W16_TARGET82) { $env:GLIMMER_W16_TARGET82 } else { '1' }
$env:GLIMMER_PREFILL_W8A8_MIN_M = if ($env:GLIMMER_PREFILL_W8A8_MIN_M) { $env:GLIMMER_PREFILL_W8A8_MIN_M } else { '768' }
$env:GLIMMER_PREFILL_W8A8_BUDGET_MB = if ($env:GLIMMER_PREFILL_W8A8_BUDGET_MB) { $env:GLIMMER_PREFILL_W8A8_BUDGET_MB } else { [string]$preset.W8a8BudgetMb }
$env:GLIMMER_W8A8_PAIR_DEQUANT = if ($env:GLIMMER_W8A8_PAIR_DEQUANT) { $env:GLIMMER_W8A8_PAIR_DEQUANT } else { '1' }
$env:GLIMMER_W8A8_FUSE_DOWN = if ($env:GLIMMER_W8A8_FUSE_DOWN) { $env:GLIMMER_W8A8_FUSE_DOWN } else { '1' }
$env:GLIMMER_PREFILL_PARTS_MB = if ($env:GLIMMER_PREFILL_PARTS_MB) { $env:GLIMMER_PREFILL_PARTS_MB } else { '96' }
$defaultHidraft = if ($hasDraft) { [string]$preset.HidraftMb } else { '0' }
$env:GLIMMER_HIDRAFT = if ($env:GLIMMER_HIDRAFT) { $env:GLIMMER_HIDRAFT } else { if ($hasDraft) { '1' } else { '0' } }
$env:GLIMMER_HIDRAFT_HOST_MB = if ($env:GLIMMER_HIDRAFT_HOST_MB) { $env:GLIMMER_HIDRAFT_HOST_MB } else { $defaultHidraft }
$env:GLIMMER_PINNED_CACHE_MB = if ($env:GLIMMER_PINNED_CACHE_MB) { $env:GLIMMER_PINNED_CACHE_MB } else { [string]$preset.PinnedCacheMb }
if ($preset.TreeN) {
    $env:SPEC_TREE_N = if ($env:SPEC_TREE_N) { $env:SPEC_TREE_N } else { $preset.TreeN }
}
$env:SPEC_TREE_GROW = if ($env:SPEC_TREE_GROW) { $env:SPEC_TREE_GROW } else { '0.01,0.5,0.8' }
$env:SPEC_TREE_SFX = if ($env:SPEC_TREE_SFX) { $env:SPEC_TREE_SFX } else { '1' }
$env:LLAMA_ARG_BATCH = if ($env:LLAMA_ARG_BATCH) { $env:LLAMA_ARG_BATCH } else { '2048' }
$env:PATH = "$Bin;$env:PATH"

if (-not $CurrentDate) { $CurrentDate = (Get-Date).ToString('yyyy-MM-dd') }
if ($CurrentDate -notmatch '^\d{4}-\d{2}-\d{2}$') { throw '-CurrentDate must be YYYY-MM-DD' }
$templateKwargs = @{ current_date = $CurrentDate } | ConvertTo-Json -Compress
# Passed through the environment: Windows PowerShell 5.1 drops the inner double quotes when a JSON
# string is passed as an argument to a native exe, and llama-server then rejects '{current_date:...}'.
# Save the caller's prior value so the finally block restores it on exit.
$hadTemplateKwargs = Test-Path Env:LLAMA_ARG_CHAT_TEMPLATE_KWARGS
$prevTemplateKwargs = $env:LLAMA_ARG_CHAT_TEMPLATE_KWARGS
$env:LLAMA_ARG_CHAT_TEMPLATE_KWARGS = $templateKwargs

$serverArgs = @(
    '-m', $Target,
    '-ngl', '999', '-fa', 'on', '-np', "$Np", '-c', "$Ctx",
    '-b', "$($env:LLAMA_ARG_BATCH)", '-ub', "$($env:LLAMA_ARG_BATCH)",
    '-ctk', $ctk, '-ctv', $ctv,
    '--cache-type-k-swa', $ctks, '--cache-type-v-swa', $ctvs,
    '--cache-ram', "$($preset.CacheRam)", '-t', '4', '--poll', '0'
)
if ($hasMmproj) {
    $serverArgs += @('--mmproj', $Mmproj, '--image-max-tokens', "$($preset.ImgMaxTokens)")
}
if ($otSpec) { $serverArgs += @('-ot', $otSpec) }
if ($preset.PrefillBatch) { $serverArgs += @('--prefill-batch-size', "$($preset.PrefillBatch)") }
if ($hasDraft) {
    $serverArgs += @('--model-draft', $Draft, '-ngld', '999', '--spec-type', 'draft-dflash', '--spec-draft-n-max', '15')
    if ($DraftNp -gt 0) { $serverArgs += @('--spec-draft-n-parallel', "$DraftNp") }
    if ($SpecBusyMax -ge 0) { $serverArgs += @('--spec-busy-max', "$SpecBusyMax") }
}
$serverArgs += @(
    '--jinja', '--chat-template-file', $Template,
    '--temp', '1.0', '--top-p', '0.95', '--top-k', '64', '--min-p', '0.0',
    '--host', '127.0.0.1', '--port', "$Port", '--alias', 'muse-glimmer-1.5-30b'
)
if ($hasMmproj) {
    if ($CpuVision) {
        $serverArgs += '--no-mmproj-offload'
    } elseif (-not $GpuVision) {
        $serverArgs += '--mmproj-vram-swap'
    }
}
if ($useKvu) { $serverArgs += '-kvu' }
if ($Np -gt 1 -and -not $useKvu) { Write-Warning 'Np > 1 without -kvu splits context per slot and disables fast tree drafting; pass -Kvu for a shared pool.' }
if ($Lora) {
    $scale = $LoraScale.ToString([Globalization.CultureInfo]::InvariantCulture)
    $serverArgs += @('--lora-scaled', ((Split-Path -Leaf $Lora) + ':' + $scale))
}
if ($Extra) { $serverArgs += $Extra }

$proxyProc = $null
try {
    if ($ProxyPort -gt 0) {
        if (-not $Python) {
            $vp = Join-Path $Root '.venv-proxy\Scripts\python.exe'
            if (Test-Path $vp) { $Python = $vp }
        }
        if (-not $Python) {
            $cmd = Get-Command python.exe -ErrorAction SilentlyContinue
            if ($cmd) { $Python = $cmd.Source }
        }
        if (-not $Python) { throw 'ProxyPort set but python.exe not found; pass -Python or install Python 3.10+.' }
        $proxyScript = Join-Path $Root 'proxy\anthropic_compat_proxy.py'
        $proxyArgs = @('-u', $proxyScript, '--upstream', "http://127.0.0.1:$Port", '--host', '127.0.0.1', '--port', "$ProxyPort")
        $quoteArg = {
            param([string]$a)
            if ($a -notmatch '[\s"]') { return $a }
            $q = $a -replace '(\\*)"', '$1$1\"'
            $q = $q -replace '(\\+)$', '$1$1'
            return '"' + $q + '"'
        }
        $proxyArgLine = ($proxyArgs | ForEach-Object { & $quoteArg $_ }) -join ' '
        $proxyProc = Start-Process -FilePath $Python -ArgumentList $proxyArgLine -PassThru -WindowStyle Hidden
        Start-Sleep -Milliseconds 1500
        if ($proxyProc.HasExited) { throw "proxy exited ($($proxyProc.ExitCode)); install dependencies: python -m pip install -r proxy\requirements.txt" }
        Write-Host "[glimmer-turbo] compatibility proxy http://127.0.0.1:$ProxyPort -> upstream http://127.0.0.1:$Port"
    }
    $loraNote = if ($Lora) { "  lora=$(Split-Path -Leaf $Lora):$scale" } else { '' }
    $otNote = if ($otSpec) { "  ot=$otSpec" } else { '' }
    $gpuNote = if ($visibleGpu) { "  gpu=$visibleGpu" } else { '' }
    Write-Host "[glimmer-turbo] http://127.0.0.1:$Port/v1  model=muse-glimmer-1.5-30b  mode=$Mode  ctx=$Ctx  kv=$ctk/$ctv swa=$ctks/$ctvs  np=$Np  kvu=$useKvu  draft=$hasDraft  draft_np=$DraftNp  busy_max=$SpecBusyMax  gpu_vision=$GpuVision  tree_n=$($env:SPEC_TREE_N)$otNote$gpuNote$loraNote"
    if ($Lora) { Push-Location (Split-Path -Parent $Lora) }
    try {
        & $Exe @serverArgs
        $rc = $LASTEXITCODE
    } finally {
        if ($Lora) { Pop-Location }
    }
} finally {
    if ($proxyProc -and -not $proxyProc.HasExited) { Stop-Process -Id $proxyProc.Id -Force -ErrorAction SilentlyContinue }
    if ($hadTemplateKwargs) {
        $env:LLAMA_ARG_CHAT_TEMPLATE_KWARGS = $prevTemplateKwargs
    } else {
        Remove-Item Env:LLAMA_ARG_CHAT_TEMPLATE_KWARGS -ErrorAction SilentlyContinue
    }
}
exit $rc
