#requires -Version 5.1
<#
  Launch glimmer-turbo on Windows with Meta's recommended sampling
  (temperature 1.0, top_p 0.95, top_k 64, min_p 0.0), 524,288 context, q8_0 KV,
  DFlash-2 adaptive tree (SPEC_TREE_N=32). Optionally starts the mixed OpenAI/Anthropic compatibility proxy.
#>
param(
    [string]$ModelsDir = '',
    [string]$BuildDir = '',
    [int]$Port = 8080,
    [int]$ProxyPort = 0,
    [int]$Ctx = 524288,
    [int]$Np = 1,
    [switch]$Kvu,
    [switch]$GpuVision,
    [int]$MinFreeMiB = 20480,
    [switch]$SkipGuard,
    [string]$Python = '',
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
    $free = [int](& nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | Select-Object -First 1)
    if ($free -lt $MinFreeMiB) { throw "only $free MiB free VRAM; need >= $MinFreeMiB MiB (close other GPU apps or pass -SkipGuard / lower -MinFreeMiB)" }
    foreach ($p in @($Port, $ProxyPort) | Where-Object { $_ -gt 0 }) {
        if (Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue) { throw "port $p is already in use" }
    }
}
$env:SPEC_TREE_N = if ($env:SPEC_TREE_N) { $env:SPEC_TREE_N } else { '32' }
$env:SPEC_TREE_GROW = if ($env:SPEC_TREE_GROW) { $env:SPEC_TREE_GROW } else { '0.01,0.5,0.8' }
$env:LLAMA_ARG_BATCH = if ($env:LLAMA_ARG_BATCH) { $env:LLAMA_ARG_BATCH } else { '1536' }
$env:PATH = "$Bin;$env:PATH"

$serverArgs = @(
    '-m', $Target, '--mmproj', $Mmproj, '--image-max-tokens', '4096',
    '-ngl', '999', '-fa', 'on', '-np', "$Np", '-c', "$Ctx", '-ctk', 'q8_0', '-ctv', 'q8_0',
    '--model-draft', $Draft, '-ngld', '999', '--spec-type', 'draft-dflash', '--spec-draft-n-max', '15',
    '--jinja', '--chat-template-file', $Template,
    '--temp', '1.0', '--top-p', '0.95', '--top-k', '64', '--min-p', '0.0',
    '--host', '127.0.0.1', '--port', "$Port", '--alias', 'qwen4-35b-a3b,muse-glimmer-1.5-30b'
)
if (-not $GpuVision) { $serverArgs += '--no-mmproj-offload' }
if ($Kvu) { $serverArgs += '-kvu' }
if ($Np -gt 1 -and -not $Kvu) { Write-Warning 'Np > 1 without -Kvu splits context per slot and disables fast tree drafting; pass -Kvu for a shared pool.' }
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
    Write-Host "[glimmer-turbo] http://127.0.0.1:$Port/v1  model=qwen4-35b-a3b  ctx=$Ctx  np=$Np  gpu_vision=$GpuVision"
    & $Exe @serverArgs
    $rc = $LASTEXITCODE
} finally {
    if ($proxyProc -and -not $proxyProc.HasExited) { Stop-Process -Id $proxyProc.Id -Force -ErrorAction SilentlyContinue }
}
exit $rc
