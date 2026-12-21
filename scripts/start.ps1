#requires -Version 5.1
<#
  Launch glimmer-turbo on Windows with Meta's recommended sampling
  (temperature 1.0, top_p 0.95, top_k 64, min_p 0.0), CPU-offloaded vision
  and the v0.4.0 sm_86 kernels (U4->S8 IMMA, S1 sparse per-sequence attention,
  256-row in-graph top-k, decoupled draft concurrency).
  Modes (default: 1m):
    1m       - 1,048,576 ctx, -np 8 -kvu, global q4_1/q4_1 + SWA q8_0/q8_0,
               draft-n-parallel 4, spec-busy-max 2, SPEC_TREE_N=16 (default)
    512k     - 524,288 ctx, -np 1, global q8_0/q8_0 + SWA q8_0/q8_0,
               SPEC_TREE_N=32 (max single-stream q8_0 global KV)
    batch64  - 262,144 ctx, -np 64 -kvu, global q4_1/q4_1 + SWA q8_0/q8_0,
               draft-n-parallel 4, spec-busy-max 2, SPEC_TREE_N=16
    batch128 - 524,288 ctx, -np 128 -kvu, global q4_1/q4_1 + SWA q4_1/q4_1,
               no draft (1,243 t/s @ N=128 with >4 GiB free)
    1m-q8k   - 1,048,576 ctx, -np 1, global q8_0/q4_1 + SWA q8_0/q8_0,
               SPEC_TREE_N=16
  Overrides: -Np, -DraftNp, -SpecBusyMax, -Kvu, -Port, -Ctx.
  -ModelPath selects a local Muse Glimmer target. Add -DraftPath and/or
  -MmprojPath explicitly to enable DFlash and vision with this target.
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
    [string]$BuildDir = '',
    [int]$Port = 18020,
    [int]$ProxyPort = 0,
    [ValidateSet('1m', '512k', 'batch64', 'batch128', '1m-q8k')]
    [string]$Mode = '1m',
    [int]$Ctx = 0,
    [int]$Np = 0,
    [int]$DraftNp = -1,
    [int]$SpecBusyMax = -1,
    [switch]$Kvu,
    [switch]$GpuVision,
    [int]$MinFreeMiB = 1024,
    [switch]$SkipGuard,
    [string]$Python = '',
    [string]$CurrentDate = '',
    [string]$Gpu = '',
    [string]$Lora = '',
    [double]$LoraScale = 1.0,
    [ValidateNotNullOrEmpty()] [string]$ModelPath,
    [ValidateNotNullOrEmpty()] [string]$DraftPath,
    [ValidateNotNullOrEmpty()] [string]$MmprojPath,
    [Parameter(ValueFromRemainingArguments = $true)] [string[]]$Extra
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
if (-not $ModelsDir) { $ModelsDir = Join-Path $Root 'models' }
if (-not $BuildDir) { $BuildDir = Join-Path $Root 'llama.cpp\build' }
$Bin = Join-Path $BuildDir 'bin'
$Exe = Join-Path $Bin 'llama-server.exe'
$Target = Join-Path $ModelsDir 'Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf'
$Draft = Join-Path $ModelsDir 'dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf'
$Mmproj = Join-Path $ModelsDir 'mmproj-Muse-Glimmer-1.5-30B-INT4.gguf'
$Template = Join-Path $Root 'config\glimmer-compat.jinja'

# Per-mode presets (ctx, np, kvu, global/SWA KV types, draft concurrency, tree).
$preset = @{}
switch ($Mode) {
    '1m' {
        $preset = @{ Ctx = 1048576; Np = 8; Kvu = $true; Ctk = 'q4_1'; Ctv = 'q4_1'; Ctks = 'q8_0'; Ctvs = 'q8_0'; Draft = $true; TreeN = '16'; DraftNp = 4; Busy = 2 }
    }
    '512k' {
        $preset = @{ Ctx = 524288; Np = 1; Kvu = $false; Ctk = 'q8_0'; Ctv = 'q8_0'; Ctks = 'q8_0'; Ctvs = 'q8_0'; Draft = $true; TreeN = '32'; DraftNp = 0; Busy = 0 }
    }
    'batch64' {
        $preset = @{ Ctx = 262144; Np = 64; Kvu = $true; Ctk = 'q4_1'; Ctv = 'q4_1'; Ctks = 'q8_0'; Ctvs = 'q8_0'; Draft = $true; TreeN = '16'; DraftNp = 4; Busy = 2 }
    }
    'batch128' {
        $preset = @{ Ctx = 524288; Np = 128; Kvu = $true; Ctk = 'q4_1'; Ctv = 'q4_1'; Ctks = 'q4_1'; Ctvs = 'q4_1'; Draft = $false; TreeN = ''; DraftNp = 0; Busy = 0 }
    }
    '1m-q8k' {
        $preset = @{ Ctx = 1048576; Np = 1; Kvu = $false; Ctk = 'q8_0'; Ctv = 'q4_1'; Ctks = 'q8_0'; Ctvs = 'q8_0'; Draft = $true; TreeN = '16'; DraftNp = 0; Busy = 0 }
    }
}
$ctk = $preset.Ctk
$ctv = $preset.Ctv
$ctks = $preset.Ctks
$ctvs = $preset.Ctvs
$hasDraft = $preset.Draft
if ($Ctx -le 0) { $Ctx = $preset.Ctx }
if ($Np -le 0) { $Np = $preset.Np }
$useKvu = $preset.Kvu
if ($PSBoundParameters.ContainsKey('Kvu')) { $useKvu = [bool]$Kvu }
if ($DraftNp -lt 0) { $DraftNp = $preset.DraftNp }
if ($SpecBusyMax -lt 0) { $SpecBusyMax = $preset.Busy }

if ($ModelPath) {
    if ($DraftPath -and -not $preset.Draft) { throw '-Mode batch128 does not support -DraftPath' }
    if ($GpuVision -and -not $MmprojPath) { throw 'Supply -MmprojPath to use -GpuVision with -ModelPath' }
    $Target = $ModelPath
    $Draft = $DraftPath
    $Mmproj = $MmprojPath
    $hasDraft = [bool]$Draft
} elseif ($DraftPath -or $MmprojPath) {
    throw 'Supply -ModelPath when using -DraftPath or -MmprojPath'
}

$required = @($Exe, $Target, $Template)
if ($Mmproj) { $required += $Mmproj }
if ($hasDraft) { $required += $Draft }
foreach ($f in $required) {
    if ($ModelPath -and $f -in @($Target, $Draft, $Mmproj)) {
        $item = Get-Item -LiteralPath $f -ErrorAction SilentlyContinue
        if (-not $item -or $item.PSIsContainer -or $item.Extension -ne '.gguf' -or $item.Length -eq 0) {
            throw "Expected a non-empty .gguf file: $f (check the path and download)"
        }
    } elseif (-not (Test-Path -LiteralPath $f -PathType Leaf)) {
        throw "missing required file: $f (run scripts\build.ps1 and scripts\download_models.ps1)"
    }
}
# Absolute paths, so changing into the LoRA folder below cannot break them.
# $Draft is resolved only when the selected mode uses a drafter (batch128 has none).
$Exe, $Target, $Template = @($Exe, $Target, $Template) | ForEach-Object { (Resolve-Path -LiteralPath $_).Path }
if ($Mmproj) { $Mmproj = (Resolve-Path -LiteralPath $Mmproj).Path }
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
    if (-not $foundDlls) { throw 'CUDA runtime DLLs (cublas/cublasLt/cudart) missing beside llama-server.exe and no CUDA Toolkit found; install CUDA 12.8+ or run scripts\build.ps1.' }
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

# v0.4.0 kernel/runtime env defaults (existing env values win).
$env:GLIMMER_Q8_ATTN = if ($env:GLIMMER_Q8_ATTN) { $env:GLIMMER_Q8_ATTN } else { '1' }
$env:GLIMMER_MASK_FREE = if ($env:GLIMMER_MASK_FREE) { $env:GLIMMER_MASK_FREE } else { '1' }
$env:GLIMMER_MASKFREE_SKIP = if ($env:GLIMMER_MASKFREE_SKIP) { $env:GLIMMER_MASKFREE_SKIP } else { 'auto' }
$env:GLIMMER_U4_S8 = if ($env:GLIMMER_U4_S8) { $env:GLIMMER_U4_S8 } else { '1' }
$env:GLIMMER_S1_ATTN = if ($env:GLIMMER_S1_ATTN) { $env:GLIMMER_S1_ATTN } else { '1' }
$env:GLIMMER_W16_DBUF = if ($env:GLIMMER_W16_DBUF) { $env:GLIMMER_W16_DBUF } else { '0' }
if ($hasDraft -and $preset.TreeN) {
    $env:SPEC_TREE_N = if ($env:SPEC_TREE_N) { $env:SPEC_TREE_N } else { $preset.TreeN }
}
$env:SPEC_TREE_GROW = if ($env:SPEC_TREE_GROW) { $env:SPEC_TREE_GROW } else { '0.01,0.5,0.8' }
$env:LLAMA_ARG_BATCH = if ($env:LLAMA_ARG_BATCH) { $env:LLAMA_ARG_BATCH } else { '1536' }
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

$serverArgs = @('-m', $Target)
if ($Mmproj) { $serverArgs += @('--mmproj', $Mmproj, '--image-max-tokens', '4096') }
$serverArgs += @(
    '-ngl', '999', '-fa', 'on', '-np', "$Np", '-c', "$Ctx", '-ctk', $ctk, '-ctv', $ctv,
    '--cache-type-k-swa', $ctks, '--cache-type-v-swa', $ctvs
)
if ($hasDraft) {
    $serverArgs += @('--model-draft', $Draft, '-ngld', '999', '--spec-type', 'draft-dflash', '--spec-draft-n-max', '15')
    if ($DraftNp -gt 0) { $serverArgs += @('--spec-draft-n-parallel', "$DraftNp") }
    if ($SpecBusyMax -gt 0) { $serverArgs += @('--spec-busy-max', "$SpecBusyMax") }
}
$serverArgs += @(
    '--jinja', '--chat-template-file', $Template,
    '--temp', '1.0', '--top-p', '0.95', '--top-k', '64', '--min-p', '0.0',
    '--host', '127.0.0.1', '--port', "$Port", '--alias', 'muse-glimmer-1.5-30b'
)
if ($Mmproj -and -not $GpuVision) { $serverArgs += '--no-mmproj-offload' }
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
    $gpuNote = if ($visibleGpu) { "  gpu=$visibleGpu" } else { '' }
    Write-Host "[glimmer-turbo] http://127.0.0.1:$Port/v1  model=muse-glimmer-1.5-30b  mode=$Mode  ctx=$Ctx  kv=$ctk/$ctv swa=$ctks/$ctvs  np=$Np  kvu=$useKvu  draft=$hasDraft  draft_np=$DraftNp  busy_max=$SpecBusyMax  gpu_vision=$GpuVision  tree_n=$($env:SPEC_TREE_N)$gpuNote$loraNote"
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
