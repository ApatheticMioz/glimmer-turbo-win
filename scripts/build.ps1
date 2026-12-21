#requires -Version 5.1
<#
  Native Windows build of glimmer-turbo (llama.cpp pinned commit + audited patch).
  Requires: Windows 10/11 x64, Visual Studio 2022 Build Tools (Desktop C++ workload),
  CUDA Toolkit 12.8+ (13.1 tested), Git for Windows, tar.exe and curl.exe (both ship with Win11).
#>
param(
    [string]$Arch = '',
    [int]$Jobs = 0,
    [string]$CudaHome = '',
    [string]$BuildDir = '',
    [switch]$ForceReextract
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$LlamaCommit = 'e922afc6eaafefa3aafe1ef5a806643171b46841'
$TarballUrl = "https://github.com/ggml-org/llama.cpp/archive/$LlamaCommit.tar.gz"
$TarballSha = 'f49fc1fd6fb450aa0e2bb1cfdf26530606913c2cd7f6228a3816d499f228ea89'
$Patch = Join-Path $Root 'patches\glimmer-turbo.patch'
$PatchSha = '8c469cf8338ea196b03c36d6c8f84667d71b90280475822e84ecc6e5a961db43'
$W8Patch = Join-Path $Root 'patches\glimmer-w8-attn.patch'
$W8PatchSha = '01fa09db03f070cc35f29c950202ae35fbd4f38d921fa68ecb62350f269b9ead'
$V030Patch = Join-Path $Root 'patches\glimmer-v030-longctx.patch'
$V030PatchSha = 'c4995644b94060410a863328a4873a0e31d15a9ae2a832028320a0079354ad35'
$NoThinkPatch = Join-Path $Root 'patches\glimmer-nothink-parser.patch'
$NoThinkPatchSha = '512332731a4a9e53258951e43c57b5a2b50726d94149e758b8438d17a80997c0'
$V040Patch = Join-Path $Root 'patches\glimmer-v040-1m-concurrency-sm86.patch'
$V040PatchSha = 'e6156d592f63691f65a222cacfd5380db022d71eaec3c49bfbe1727e621d4e33'
$V041Patch = Join-Path $Root 'patches\glimmer-v041-compact-mask-guards.patch'
$V041PatchSha = '14a7d8fd2c44d54f76b50f685102cce734d4a374ee8ab2495453fef0b25f418d'
$Downloads = Join-Path $Root 'downloads'
$Source = Join-Path $Root 'llama.cpp'
if (-not $BuildDir) { $BuildDir = Join-Path $Source 'build' }
if (-not $Jobs -or $Jobs -lt 1) { $Jobs = [Math]::Max(1, [Math]::Min(12, [Environment]::ProcessorCount)) }

function Find-Cuda([string]$Preferred) {
    $cands = @()
    if ($Preferred) { $cands += $Preferred }
    if ($env:CUDA_PATH) { $cands += $env:CUDA_PATH }
    if ($env:CUDA_HOME) { $cands += $env:CUDA_HOME }
    $root = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA'
    if (Test-Path $root) {
        $cands += Get-ChildItem $root -Directory | Sort-Object { try { [version]($_.Name -replace '^v','') } catch { [version]'0.0' } } -Descending | ForEach-Object FullName
    }
    foreach ($c in $cands) {
        if ($c -and (Test-Path (Join-Path $c 'bin\nvcc.exe'))) { return $c }
    }
    throw 'CUDA Toolkit not found. Pass -CudaHome "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1".'
}

function Find-VsVars {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    $vsPath = $null
    if (Test-Path $vswhere) {
        $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    }
    if (-not $vsPath) {
        foreach ($v in @(
            'C:\Program Files\Microsoft Visual Studio\2022\BuildTools',
            'C:\Program Files\Microsoft Visual Studio\2022\Community',
            'C:\Program Files\Microsoft Visual Studio\2022\Professional',
            'C:\Program Files\Microsoft Visual Studio\2022\Enterprise',
            'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools'
        )) { if (Test-Path (Join-Path $v 'VC\Auxiliary\Build\vcvars64.bat')) { $vsPath = $v; break } }
    }
    if (-not $vsPath) { throw 'Visual Studio 2022 with Desktop C++ build tools was not found.' }
    $vcvars = Join-Path $vsPath 'VC\Auxiliary\Build\vcvars64.bat'
    $cmake = Join-Path $vsPath 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
    $ninja = Join-Path $vsPath 'Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe'
    if (-not (Test-Path $cmake)) { $cmake = (Get-Command cmake.exe -ErrorAction SilentlyContinue).Source }
    if (-not (Test-Path $ninja)) { $ninja = (Get-Command ninja.exe -ErrorAction SilentlyContinue).Source }
    if (-not $cmake) { throw 'CMake 3.25+ not found (install VS CMake tools or CMake on PATH).' }
    if (-not $ninja) { throw 'Ninja not found (install VS CMake tools or Ninja on PATH).' }
    return @{ VcVars = $vcvars; CMake = $cmake; Ninja = $ninja }
}

$CudaHome = Find-Cuda $CudaHome
$vs = Find-VsVars
if (-not $Arch) {
    $cap = (& nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>$null | Select-Object -First 1)
    if ($cap) { $Arch = ($cap.Trim() -replace '\.', '') }
    if (-not $Arch) { $Arch = '86' }
}
Write-Host "[build] CUDA=$CudaHome  arch=sm_$Arch  jobs=$Jobs"
Write-Host "[build] source=$Source  build=$BuildDir"

New-Item -ItemType Directory -Force $Downloads | Out-Null
$tarball = Join-Path $Downloads "llama.cpp-$LlamaCommit.tar.gz"

function Get-FileSha256([string]$Path) {
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

if (-not (Test-Path -LiteralPath $Patch)) { throw "missing upstream patch: $Patch" }
$gotUp = Get-FileSha256 $Patch
if ($gotUp -ne $PatchSha) { throw "glimmer-turbo.patch SHA-256 mismatch: expected $PatchSha got $gotUp" }
if (-not (Test-Path -LiteralPath $W8Patch)) { throw "missing follow-up patch: $W8Patch" }
$gotW8 = Get-FileSha256 $W8Patch
if ($gotW8 -ne $W8PatchSha) { throw "glimmer-w8-attn.patch SHA-256 mismatch: expected $W8PatchSha got $gotW8" }
if (-not (Test-Path -LiteralPath $V030Patch)) { throw "missing v0.3.0 long-context patch: $V030Patch" }
$gotV030 = Get-FileSha256 $V030Patch
if ($gotV030 -ne $V030PatchSha) { throw "glimmer-v030-longctx.patch SHA-256 mismatch: expected $V030PatchSha got $gotV030" }
if (-not (Test-Path -LiteralPath $NoThinkPatch)) { throw "missing no-think parser patch: $NoThinkPatch" }
$gotNoThink = Get-FileSha256 $NoThinkPatch
if ($gotNoThink -ne $NoThinkPatchSha) { throw "glimmer-nothink-parser.patch SHA-256 mismatch: expected $NoThinkPatchSha got $gotNoThink" }
if (-not (Test-Path -LiteralPath $V040Patch)) { throw "missing v0.4.0 patch: $V040Patch" }
$gotV040 = Get-FileSha256 $V040Patch
if ($gotV040 -ne $V040PatchSha) { throw "glimmer-v040-1m-concurrency-sm86.patch SHA-256 mismatch: expected $V040PatchSha got $gotV040" }
if (-not (Test-Path -LiteralPath $V041Patch)) { throw "missing v0.4.1 patch: $V041Patch" }
$gotV041 = Get-FileSha256 $V041Patch
if ($gotV041 -ne $V041PatchSha) { throw "glimmer-v041-compact-mask-guards.patch SHA-256 mismatch: expected $V041PatchSha got $gotV041" }

$needExtract = $ForceReextract -or -not (Test-Path (Join-Path $Source 'src\llama-q4u.h'))
if ($needExtract) {
    if (-not (Test-Path $tarball) -or (Get-FileSha256 $tarball) -ne $TarballSha) {
        Write-Host "[build] downloading pinned llama.cpp source tarball..."
        & curl.exe -fL --retry 5 --retry-delay 2 -o $tarball $TarballUrl
        if ($LASTEXITCODE -ne 0) { throw "download failed: $TarballUrl" }
        $got = Get-FileSha256 $tarball
        if ($got -ne $TarballSha) { throw "llama.cpp tarball SHA-256 mismatch: expected $TarballSha got $got" }
    }
    $tmp = Join-Path $Source '..\_llama_extract'
    if (Test-Path $tmp) { Remove-Item $tmp -Recurse -Force }
    New-Item -ItemType Directory -Force $tmp | Out-Null
    & tar.exe -xzf $tarball -C $tmp
    if ($LASTEXITCODE -ne 0) { throw 'tar extraction failed' }
    $inner = Get-ChildItem $tmp -Directory | Select-Object -First 1
    if (-not $inner) { throw 'unexpected tarball layout' }
    if (Test-Path $Source) { Remove-Item $Source -Recurse -Force }
    Move-Item $inner.FullName $Source
    Remove-Item $tmp -Recurse -Force
    & git -C $Source init -q
    & git -C $Source config core.autocrlf false
    Write-Host "[build] applying glimmer-turbo.patch..."
    & git -C $Source apply --whitespace=nowarn $Patch
    if ($LASTEXITCODE -ne 0) { throw 'git apply failed' }
    if (-not (Test-Path (Join-Path $Source 'src\llama-q4u.h'))) { throw 'patch did not apply (llama-q4u.h missing)' }
} else {
    Write-Host '[build] patched source already present; skipping extract/patch'
}
$w8Marker = Select-String -LiteralPath (Join-Path $Source 'ggml\src\ggml-cuda\smallops.cu') -Pattern 'const bool attn_w8' -Quiet
if (-not $w8Marker) {
    Write-Host '[build] applying glimmer-w8-attn.patch...'
    & git -C $Source apply --whitespace=nowarn $W8Patch
    if ($LASTEXITCODE -ne 0) { throw 'glimmer-w8-attn.patch failed to apply' }
}
$v030Marker = Select-String -LiteralPath (Join-Path $Source 'common\arg.cpp') -Pattern 'cache-type-k-swa' -Quiet
if (-not $v030Marker) {
    Write-Host '[build] applying glimmer-v030-longctx.patch...'
    & git -C $Source apply --whitespace=nowarn $V030Patch
    if ($LASTEXITCODE -ne 0) { throw 'glimmer-v030-longctx.patch failed to apply' }
}
$noThinkMarker = $false
foreach ($parser in @('common\parsers\muse.cpp', 'common\parsers\muse-glimmer.cpp')) {
    $parserPath = Join-Path $Source $parser
    if ((Test-Path -LiteralPath $parserPath) -and (Select-String -LiteralPath $parserPath -Pattern 'no_think_gen' -Quiet)) {
        $noThinkMarker = $true
    }
}
if (-not $noThinkMarker) {
    Write-Host '[build] applying glimmer-nothink-parser.patch...'
    & git -C $Source apply --whitespace=nowarn $NoThinkPatch
    if ($LASTEXITCODE -ne 0) { throw 'glimmer-nothink-parser.patch failed to apply' }
}
$v040Marker = (Test-Path -LiteralPath (Join-Path $Source 'common\parsers\muse.cpp')) -and
    (Select-String -LiteralPath (Join-Path $Source 'common\arg.cpp') -Pattern 'spec-busy-max' -Quiet) -and
    (Select-String -LiteralPath (Join-Path $Source 'ggml\src\ggml-cuda\u4.cu') -Pattern 'u4_mul_mat_s8' -Quiet)
if (-not $v040Marker) {
    Write-Host '[build] applying glimmer-v040-1m-concurrency-sm86.patch...'
    & git -C $Source apply --whitespace=nowarn $V040Patch
    if ($LASTEXITCODE -ne 0) { throw 'glimmer-v040-1m-concurrency-sm86.patch failed to apply' }
}
$v041Marker = Select-String -LiteralPath (Join-Path $Source 'src\llama-kv-cache.cpp') -Pattern 'ggml_backend_buffer_is_host\(layer\.k->buffer\)' -Quiet
if (-not $v041Marker) {
    Write-Host '[build] applying glimmer-v041-compact-mask-guards.patch...'
    & git -C $Source apply --whitespace=nowarn $V041Patch
    if ($LASTEXITCODE -ne 0) { throw 'glimmer-v041-compact-mask-guards.patch failed to apply' }
}
if (-not (Select-String -LiteralPath (Join-Path $Source 'src\llama-kv-cache.cpp') -Pattern 'ggml_backend_buffer_is_host\(layer\.k->buffer\)' -Quiet)) {
    throw 'v0.4.1 compact-mask host/type guard missing after patch: src\llama-kv-cache.cpp'
}
if (-not (Select-String -LiteralPath (Join-Path $Source 'common\parsers\muse.cpp') -Pattern 'no_think_gen' -Quiet)) {
    throw 'no-think parser fix missing after patch: common\parsers\muse.cpp'
}
if (-not (Select-String -LiteralPath (Join-Path $Source 'src\llama-context.h') -Pattern 'max_rows = 256' -Quiet)) {
    throw 'v0.4.0 topk.max_rows=256 fix missing after patch'
}
# Verify the patched CUDA files before an incremental build (prevents silently building an experimental tree).
$expectedCuda = @{
    'smallops.cu'         = 'dd98ae7ed4ff125b87f0ceb0db58d66489b33d1127f9bbf8eddc70e6f3a3ff64'
    'smallops-fattn.cuh'  = '1624d850db16f83f002b9c1f8a495dac756bbdb8f283ff98f0272a005581f792'
    'smallops-kernels.cuh' = '304e227aecee92e77e5cd1d148987a539cfb6715f18c8af9c0573e386be8b662'
    'u4.cu'               = '01591c450151daa38a1bb8f3631ebcffd6c3edbfe5c1f0d438f6adb28c978623'
    'u4-kernels.cuh'      = 'e83539e9a5850f86c6084c2cc9e3e2b100f39bea973d1fb624d0c2a686ea9099'
}
foreach ($name in $expectedCuda.Keys) {
    $fp = Join-Path $Source "ggml\src\ggml-cuda\$name"
    $got = Get-FileSha256 $fp
    if ($got -ne $expectedCuda[$name]) {
        throw "source tree is not the pinned patched tree: $name expected $($expectedCuda[$name]) got $got (re-run with -ForceReextract to rebuild from tarball)"
    }
}

New-Item -ItemType Directory -Force $BuildDir | Out-Null
$bat = Join-Path $BuildDir 'build-win.bat'
$log = Join-Path $BuildDir 'build.log'
$batBody = @"
@echo off
call "$($vs.VcVars)"
if errorlevel 1 exit /b 1
set "CUDA_PATH=$CudaHome"
set "CUDA_HOME=$CudaHome"
set "PATH=$CudaHome\bin;$($vs.CMake | Split-Path -Parent);$($vs.Ninja | Split-Path -Parent);%PATH%"
rem GGML_NATIVE=OFF: the CPU backend uses AVX2/FMA/F16C/BMI2 instead of every instruction the build machine has.
rem With the default (native) an AVX-512 build machine makes a ggml-cpu.dll that dies with 0xc000001d on CPUs without AVX-512.
rem Explicit AVX-512/AVX-VNNI=OFF is defense-in-depth so a cached CMake tree or future default change cannot re-enable them.
"$($vs.CMake)" -S "$Source" -B "$BuildDir" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_AVX512=OFF -DGGML_AVX512_VBMI=OFF -DGGML_AVX512_VNNI=OFF -DGGML_AVX512_BF16=OFF -DGGML_AVX_VNNI=OFF -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$Arch -DCMAKE_CUDA_COMPILER="$CudaHome\bin\nvcc.exe"
if errorlevel 1 exit /b 1
"$($vs.CMake)" --build "$BuildDir" --target llama-server ggml-cuda llama-perplexity -j $Jobs
if errorlevel 1 exit /b 1
exit /b 0
"@
Set-Content -LiteralPath $bat -Value $batBody -Encoding ASCII
Write-Host "[build] compiling llama-server, ggml-cuda, llama-perplexity (log: $log)..."
& cmd.exe /d /c "`"$bat`" > `"$log`" 2>&1"
$rc = $LASTEXITCODE
if ($rc -ne 0) {
    Write-Host '[build] FAILED; last log lines:'
    Get-Content $log -Tail 40
    throw "build failed with exit code $rc"
}

$bin = Join-Path $BuildDir 'bin'
$exe = Join-Path $bin 'llama-server.exe'
if (-not (Test-Path $exe)) { throw "llama-server.exe not found at $exe" }
$dllDir = Join-Path $CudaHome 'bin\x64'
if (-not (Test-Path $dllDir)) { $dllDir = Join-Path $CudaHome 'bin' }
foreach ($pat in @('cublas64_*.dll','cublasLt64_*.dll','cudart64_*.dll')) {
    Get-ChildItem $dllDir -Filter $pat -ErrorAction SilentlyContinue | ForEach-Object {
        Copy-Item $_.FullName (Join-Path $bin $_.Name) -Force
    }
}
& $exe --version
if ($LASTEXITCODE -ne 0) { throw 'llama-server --version failed' }
Write-Host "[build] OK -> $exe"
