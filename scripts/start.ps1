#requires -Version 5.1
<#
  Launch glimmer-turbo on Windows with Meta's recommended sampling
  (temperature 1.0, top_p 0.95, top_k 64, min_p 0.0) and DFlash-2 adaptive tree.
  Modes:
    512k    - 524,288 ctx, global q8_0/q8_0 + SWA q8_0/q8_0, mask-free + Q8_blk, SPEC_TREE_N=32 (default)
    1m      - 1,048,576 ctx, global q4_1/q4_1 + SWA q8_0/q8_0, mask-free + Q8_blk, SPEC_TREE_N=16
    1m-q8k  - 1,048,576 ctx, global q8_0/q4_1 + SWA q8_0/q8_0, mask-free + Q8_blk, SPEC_TREE_N=16
  Optionally starts the mixed OpenAI/Anthropic compatibility proxy.
  -CurrentDate pins the template's current_date (default: launch date) so the prompt cache
  survives midnight; pass a fixed value for reproducible prompt hashes.
  -Gpu picks the card on a multi-GPU machine (nvidia-smi index or GPU UUID); it sets
  CUDA_VISIBLE_DEVICES, and the free-VRAM guard checks that card.
  -Lora / -LoraScale load a LoRA adapter with a strength. llama-server splits FILE:SCALE at the
  first colon, so the adapter is passed by name from its own folder (other paths are absolute).
#>
param(
    [string]$ModelsDir = '',
    [string]$BuildDir = '',
    [int]$Port = 8080,
    [int]$ProxyPort = 0,
    [ValidateSet('512k', '1m', '1m-q8k')]
    [string]$Mode = '512k',
    [int]$Ctx = 0,
    [int]$Np = 1,
    [switch]$Kvu,
    [switch]$GpuVision,
    [int]$MinFreeMiB = 20480,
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
$Bin = Join-Path $BuildDir 'bin'
$Exe = Join-Path $Bin 'llama-server.exe'
$Target = Join-Path $ModelsDir 'Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf'
$Draft = Join-Path $ModelsDir 'dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf'
$Mmproj = Join-Path $ModelsDir 'mmproj-Muse-Glimmer-1.5-30B-INT4.gguf'
$Template = Join-Path $Root 'config\glimmer-compat.jinja'

foreach ($f in @($Exe, $Target, $Draft, $Mmproj, $Template)) {
    if (-not (Test-Path -LiteralPath $f)) { throw "missing required file: $f (run scripts\build.ps1 and scripts\download_models.ps1)" }
}
# Absolute paths, so changing into the LoRA folder below cannot break them.
$Exe, $Target, $Draft, $Mmproj, $Template = @($Exe, $Target, $Draft, $Mmproj, $Template) | ForEach-Object { (Resolve-Path -LiteralPath $_).Path }
if ($Lora) {
    if (-not (Test-Path -LiteralPath $Lora)) { throw "missing LoRA adapter: $Lora" }
    $Lora = (Resolve-Path -LiteralPath $Lora).Path
}
if ($Gpu) { $env:CUDA_VISIBLE_DEVICES = $Gpu }
$visibleGpu = "$env:CUDA_VISIBLE_DEVICES".Split(',')[0].Trim()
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
    $smiArgs = @('--query-gpu=memory.free', '--format=csv,noheader,nounits')
    if ($visibleGpu) { $smiArgs += "--id=$visibleGpu" }
    $free = [int](& nvidia-smi @smiArgs | Select-Object -First 1)
    if ($free -lt $MinFreeMiB) { throw "only $free MiB free VRAM; need >= $MinFreeMiB MiB (close other GPU apps or pass -SkipGuard / lower -MinFreeMiB)" }
    foreach ($p in @($Port, $ProxyPort) | Where-Object { $_ -gt 0 }) {
        if (Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue) { throw "port $p is already in use" }
    }
}
switch ($Mode) {
    '512k'   { $ctk = 'q8_0'; $ctv = 'q8_0'; $ctks = 'q8_0'; $ctvs = 'q8_0'; $defaultTreeN = '32' }
    '1m'     { $ctk = 'q4_1'; $ctv = 'q4_1'; $ctks = 'q8_0'; $ctvs = 'q8_0'; $defaultTreeN = '16' }
    '1m-q8k' { $ctk = 'q8_0'; $ctv = 'q4_1'; $ctks = 'q8_0'; $ctvs = 'q8_0'; $defaultTreeN = '16' }
}
if ($Ctx -le 0) { $Ctx = if ($Mode -eq '512k') { 524288 } else { 1048576 } }
$env:GLIMMER_Q8_ATTN = if ($env:GLIMMER_Q8_ATTN) { $env:GLIMMER_Q8_ATTN } else { '1' }
$env:GLIMMER_MASK_FREE = if ($env:GLIMMER_MASK_FREE) { $env:GLIMMER_MASK_FREE } else { '1' }
$env:SPEC_TREE_N = if ($env:SPEC_TREE_N) { $env:SPEC_TREE_N } else { $defaultTreeN }
$env:SPEC_TREE_GROW = if ($env:SPEC_TREE_GROW) { $env:SPEC_TREE_GROW } else { '0.01,0.5,0.8' }
$env:LLAMA_ARG_BATCH = if ($env:LLAMA_ARG_BATCH) { $env:LLAMA_ARG_BATCH } else { '1536' }
$env:PATH = "$Bin;$env:PATH"

if (-not $CurrentDate) { $CurrentDate = (Get-Date).ToString('yyyy-MM-dd') }
if ($CurrentDate -notmatch '^\d{4}-\d{2}-\d{2}$') { throw '-CurrentDate must be YYYY-MM-DD' }
$templateKwargs = @{ current_date = $CurrentDate } | ConvertTo-Json -Compress
# Passed through the environment: Windows PowerShell 5.1 drops the inner double quotes when a JSON
# string is passed as an argument to a native exe, and llama-server then rejects '{current_date:...}'.
$env:LLAMA_ARG_CHAT_TEMPLATE_KWARGS = $templateKwargs

$serverArgs = @(
    '-m', $Target, '--mmproj', $Mmproj, '--image-max-tokens', '4096',
    '-ngl', '999', '-fa', 'on', '-np', "$Np", '-c', "$Ctx", '-ctk', $ctk, '-ctv', $ctv, '-ctks', $ctks, '-ctvs', $ctvs,
    '--model-draft', $Draft, '-ngld', '999', '--spec-type', 'draft-dflash', '--spec-draft-n-max', '15',
    '--jinja', '--chat-template-file', $Template,
    '--temp', '1.0', '--top-p', '0.95', '--top-k', '64', '--min-p', '0.0',
    '--host', '127.0.0.1', '--port', "$Port", '--alias', 'muse-glimmer-1.5-30b'
)
if (-not $GpuVision) { $serverArgs += '--no-mmproj-offload' }
if ($Kvu) { $serverArgs += '-kvu' }
if ($Np -gt 1 -and -not $Kvu) { Write-Warning 'Np > 1 without -Kvu splits context per slot and disables fast tree drafting; pass -Kvu for a shared pool.' }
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
        $proxyProc = Start-Process -FilePath $Python -ArgumentList $proxyArgs -PassThru -WindowStyle Hidden
        Start-Sleep -Milliseconds 1500
        if ($proxyProc.HasExited) { throw "proxy exited ($($proxyProc.ExitCode)); install dependencies: python -m pip install -r proxy\requirements.txt" }
        Write-Host "[glimmer-turbo] compatibility proxy http://127.0.0.1:$ProxyPort -> upstream http://127.0.0.1:$Port"
    }
    $loraNote = if ($Lora) { "  lora=$(Split-Path -Leaf $Lora):$scale" } else { '' }
    $gpuNote = if ($visibleGpu) { "  gpu=$visibleGpu" } else { '' }
    Write-Host "[glimmer-turbo] http://127.0.0.1:$Port/v1  model=muse-glimmer-1.5-30b  mode=$Mode  ctx=$Ctx  kv=$ctk/$ctv swa=$ctks/$ctvs  np=$Np  gpu_vision=$GpuVision  tree_n=$($env:SPEC_TREE_N)$gpuNote$loraNote"
    if ($Lora) { Push-Location (Split-Path -Parent $Lora) }
    try {
        & $Exe @serverArgs
        $rc = $LASTEXITCODE
    } finally {
        if ($Lora) { Pop-Location }
    }
} finally {
    if ($proxyProc -and -not $proxyProc.HasExited) { Stop-Process -Id $proxyProc.Id -Force -ErrorAction SilentlyContinue }
}
exit $rc
