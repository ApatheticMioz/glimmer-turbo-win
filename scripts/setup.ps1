#requires -Version 5.1
<#
  One-command setup for glimmer-turbo on Windows:
    1) build.ps1      download patched llama.cpp source + compile with CUDA (MSVC)
    2) download_models.ps1  fetch + SHA-256 verify official Meta INT4 files (~19.2 GB)
  Models/ and llama.cpp/ are gitignored.
#>
param(
    [switch]$SkipBuild,
    [switch]$SkipModels,
    [switch]$SkipProxyDeps,
    [int]$Jobs = 0,
    [int]$Threads = 16,
    [string]$Arch = '',
    [string]$CudaHome = '',
    [string]$Python = ''
)
$ErrorActionPreference = 'Stop'
if (-not $SkipBuild) {
    $bargs = @{}
    if ($Jobs) { $bargs.Jobs = $Jobs }
    if ($Arch) { $bargs.Arch = $Arch }
    if ($CudaHome) { $bargs.CudaHome = $CudaHome }
    & (Join-Path $PSScriptRoot 'build.ps1') @bargs
    if ($LASTEXITCODE -ne 0 -and $LASTEXITCODE) { throw 'build.ps1 failed' }
}
if (-not $SkipModels) {
    $margs = @{ Threads = $Threads }
    if ($Python) { $margs.Python = $Python }
    & (Join-Path $PSScriptRoot 'download_models.ps1') @margs
}
if (-not $SkipProxyDeps) {
    if (-not $Python) {
        $cmd = Get-Command python.exe -ErrorAction SilentlyContinue
        if ($cmd) { $Python = $cmd.Source }
    }
    if ($Python) {
        $venv = Join-Path $PSScriptRoot '..\.venv-proxy'
        if (-not (Test-Path $venv)) { & $Python -m venv $venv }
        $vpy = Join-Path $venv 'Scripts\python.exe'
        & $vpy -m pip install -q -r (Join-Path $PSScriptRoot '..\proxy\requirements.txt')
    } else {
        Write-Warning 'Python not found; skipping optional proxy dependencies (compatibility proxy needs Python 3.10+).'
    }
}
Write-Host ''
Write-Host 'Setup complete. Start the server with:'
Write-Host '  powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Port 8080'
Write-Host 'Mixed OpenAI/Anthropic compatibility endpoint:'
Write-Host '  .venv-proxy\Scripts\python.exe ... automatically used with -ProxyPort 18020 (after installing proxy deps)'
Write-Host '  powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Port 18030 -ProxyPort 18020'
