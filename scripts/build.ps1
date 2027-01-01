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
$V060Patch = Join-Path $Root 'patches\glimmer-v060-w8a8-hidraft-maskfree-swarm.patch'
$V060PatchSha = '5c4db97a3d4b505110f6ede04eda1a8a61617d894c01fc0c525d7f0a5b27b4bd'
$V070Patch = Join-Path $Root 'patches\glimmer-v070-zero-fallback.patch'
$V070PatchSha = 'f3f96b80758d7f0d1b69f67cf4bb677ca446018b6d951c082ca467d3e4c5d908'
$V070SrpfPatch = Join-Path $Root 'patches\glimmer-v070-srpf-sched.patch'
$V070SrpfPatchSha = 'ae1632c6cf2e71834906247c84a051a2b779e6b66357e1f28ff4e1114c9437a2'
$V073SwaDonorPatch = Join-Path $Root 'patches\glimmer-v073-swa-donor-guard.patch'
$V073SwaDonorPatchSha = 'acc27763b9c6775a07ac51d3d347f98c65eab4b01973be639a560035b5e94a67'
$KvRowsF16Patch = Join-Path $Root 'patches\glimmer-v080-kv-rows-f16.patch'
$KvRowsF16PatchSha = 'f660c28443f39f9e7a9f03990159b64fe6599e1f6d465ee802ae13fd7121306e'
$MmqRequantPatch = Join-Path $Root 'patches\glimmer-v080-mmq-requant-q8.patch'
$MmqRequantPatchSha = '654c03ee51548fc397654e18229d50828dd17bb86e5a385a3086c773a53fabb1'
$DflashSchedPatch = Join-Path $Root 'patches\glimmer-v080-dflash-sched-fix.patch'
$DflashSchedPatchSha = 'd2ffc124f6836a97d019d0208b44c91e1e6223fad18f88ff5e6df999d5515b9c'
$SpecAdaptPatch = Join-Path $Root 'patches\glimmer-v080-spec-adapt.patch'
$SpecAdaptPatchSha = '44952365410023d62b983b0fea309816d41d19e3ef7129eca9a85438fe3847fa'
$W8a8DirectPackPatch = Join-Path $Root 'patches\glimmer-w8a8-direct-pack.patch'
$W8a8DirectPackPatchSha = '7b5ebf4006e649613041bd805d6edbd982071231a0aff796e8bf17a069d4da3b'
$SfxLongPromptPatch = Join-Path $Root 'patches\glimmer-sfx-long-prompt.patch'
$SfxLongPromptPatchSha = 'eeb5c75d78980d2ee3d08bd3348720bd4a7649bb630ea13a3d6740cdb3eb557b'
$RestorePpPatch = Join-Path $Root 'patches\glimmer-restore-pp.patch'
$RestorePpPatchSha = '7c9a94604f9747c974e5a605e7d3b8c247dc97aa6581a444bc5f1006756460d5'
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
if (-not (Test-Path -LiteralPath $V060Patch)) { throw "missing v0.6.0 patch: $V060Patch" }
$gotV060 = Get-FileSha256 $V060Patch
if ($gotV060 -ne $V060PatchSha) { throw "glimmer-v060-w8a8-hidraft-maskfree-swarm.patch SHA-256 mismatch: expected $V060PatchSha got $gotV060" }
if (-not (Test-Path -LiteralPath $V070Patch)) { throw "missing v0.7.0 zero-fallback patch: $V070Patch" }
$gotV070 = Get-FileSha256 $V070Patch
if ($gotV070 -ne $V070PatchSha) { throw "glimmer-v070-zero-fallback.patch SHA-256 mismatch: expected $V070PatchSha got $gotV070" }
if (-not (Test-Path -LiteralPath $V070SrpfPatch)) { throw "missing v0.7.0 SRPF scheduler patch: $V070SrpfPatch" }
$gotV070Srpf = Get-FileSha256 $V070SrpfPatch
if ($gotV070Srpf -ne $V070SrpfPatchSha) { throw "glimmer-v070-srpf-sched.patch SHA-256 mismatch: expected $V070SrpfPatchSha got $gotV070Srpf" }
if (-not (Test-Path -LiteralPath $V073SwaDonorPatch)) { throw "missing v0.7.3 SWA donor guard patch: $V073SwaDonorPatch" }
$gotV073SwaDonor = Get-FileSha256 $V073SwaDonorPatch
if ($gotV073SwaDonor -ne $V073SwaDonorPatchSha) { throw "glimmer-v073-swa-donor-guard.patch SHA-256 mismatch: expected $V073SwaDonorPatchSha got $gotV073SwaDonor" }
if (-not (Test-Path -LiteralPath $KvRowsF16Patch)) { throw "missing v0.8.0 kv-rows-f16 patch: $KvRowsF16Patch" }
$gotKvRows = Get-FileSha256 $KvRowsF16Patch
if ($gotKvRows -ne $KvRowsF16PatchSha) { throw "glimmer-v080-kv-rows-f16.patch SHA-256 mismatch: expected $KvRowsF16PatchSha got $gotKvRows" }
if (-not (Test-Path -LiteralPath $MmqRequantPatch)) { throw "missing v0.8.0 mmq-requant-q8 patch: $MmqRequantPatch" }
$gotMmq = Get-FileSha256 $MmqRequantPatch
if ($gotMmq -ne $MmqRequantPatchSha) { throw "glimmer-v080-mmq-requant-q8.patch SHA-256 mismatch: expected $MmqRequantPatchSha got $gotMmq" }
if (-not (Test-Path -LiteralPath $DflashSchedPatch)) { throw "missing v0.8.0 dflash-sched-fix patch: $DflashSchedPatch" }
$gotDflashSched = Get-FileSha256 $DflashSchedPatch
if ($gotDflashSched -ne $DflashSchedPatchSha) { throw "glimmer-v080-dflash-sched-fix.patch SHA-256 mismatch: expected $DflashSchedPatchSha got $gotDflashSched" }
if (-not (Test-Path -LiteralPath $SpecAdaptPatch)) { throw "missing v0.8.0 spec-adapt patch: $SpecAdaptPatch" }
$gotSpecAdapt = Get-FileSha256 $SpecAdaptPatch
if ($gotSpecAdapt -ne $SpecAdaptPatchSha) { throw "glimmer-v080-spec-adapt.patch SHA-256 mismatch: expected $SpecAdaptPatchSha got $gotSpecAdapt" }
if (-not (Test-Path -LiteralPath $W8a8DirectPackPatch)) { throw "missing glimmer-w8a8-direct-pack.patch: $W8a8DirectPackPatch" }
$gotW8a8DirectPack = Get-FileSha256 $W8a8DirectPackPatch
if ($gotW8a8DirectPack -ne $W8a8DirectPackPatchSha) { throw "glimmer-w8a8-direct-pack.patch SHA-256 mismatch: expected $W8a8DirectPackPatchSha got $gotW8a8DirectPack" }
if (-not (Test-Path -LiteralPath $SfxLongPromptPatch)) { throw "missing glimmer-sfx-long-prompt.patch: $SfxLongPromptPatch" }
$gotSfxLongPrompt = Get-FileSha256 $SfxLongPromptPatch
if ($gotSfxLongPrompt -ne $SfxLongPromptPatchSha) { throw "glimmer-sfx-long-prompt.patch SHA-256 mismatch: expected $SfxLongPromptPatchSha got $gotSfxLongPrompt" }
if (-not (Test-Path -LiteralPath $RestorePpPatch)) { throw "missing glimmer-restore-pp.patch: $RestorePpPatch" }
$gotRestorePp = Get-FileSha256 $RestorePpPatch
if ($gotRestorePp -ne $RestorePpPatchSha) { throw "glimmer-restore-pp.patch SHA-256 mismatch: expected $RestorePpPatchSha got $gotRestorePp" }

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
$v060Marker = (Test-Path -LiteralPath (Join-Path $Source 'common\spec-ze.h')) -and
    (Test-Path -LiteralPath (Join-Path $Source 'common\spec-dfork-pmi.h')) -and
    (Test-Path -LiteralPath (Join-Path $Source 'common\spec-suffix-v5.h')) -and
    (Test-Path -LiteralPath (Join-Path $Source 'ggml\src\ggml-cuda\hidraft.cu')) -and
    (Select-String -LiteralPath (Join-Path $Source 'common\arg.cpp') -Pattern 'prefill-batch-size' -Quiet) -and
    (Test-Path -LiteralPath (Join-Path $Source 'ggml\src\ggml-cuda\glimmer-prefill-w8a8.cu'))
if (-not $v060Marker) {
    Write-Host '[build] applying glimmer-v060-w8a8-hidraft-maskfree-swarm.patch...'
    & git -C $Source apply --whitespace=nowarn $V060Patch
    if ($LASTEXITCODE -ne 0) { throw 'glimmer-v060-w8a8-hidraft-maskfree-swarm.patch failed to apply' }
}
$v070Marker = Select-String -LiteralPath (Join-Path $Source 'tools\mtmd\mtmd.cpp') -Pattern 'zero-fallback' -Quiet
if (-not $v070Marker) {
    Write-Host '[build] applying glimmer-v070-zero-fallback.patch...'
    & git -C $Source apply --whitespace=nowarn $V070Patch
    if ($LASTEXITCODE -ne 0) { throw 'glimmer-v070-zero-fallback.patch failed to apply' }
}
$v070SrpfMarker = Select-String -LiteralPath (Join-Path $Source 'tools\server\server-context.cpp') -Pattern 'prompt_skips' -Quiet
if (-not $v070SrpfMarker) {
    Write-Host '[build] applying glimmer-v070-srpf-sched.patch...'
    & git -C $Source apply --whitespace=nowarn $V070SrpfPatch
    if ($LASTEXITCODE -ne 0) { throw 'glimmer-v070-srpf-sched.patch failed to apply' }
}
$v073SwaDonorMarker = Select-String -LiteralPath (Join-Path $Source 'tools\server\server-context.cpp') -Pattern 'has_prefix_cells' -Quiet
if (-not $v073SwaDonorMarker) {
    Write-Host '[build] applying glimmer-v073-swa-donor-guard.patch...'
    & git -C $Source apply --whitespace=error-all $V073SwaDonorPatch
    if ($LASTEXITCODE -ne 0) { throw 'glimmer-v073-swa-donor-guard.patch failed to apply' }
}
$CachePrefixPatch = Join-Path $Root 'patches\glimmer-cache-prefix.patch'
$CachePrefixPatchSha = '250755280aec70b16ac79e429a9ae4e35bc6f56b9241b85e1b1008eaa34c98b8'
if (-not (Test-Path -LiteralPath $CachePrefixPatch)) { throw "missing cache prefix patch: $CachePrefixPatch" }
if ((Get-FileSha256 $CachePrefixPatch) -ne $CachePrefixPatchSha) { throw 'glimmer-cache-prefix.patch checksum mismatch' }
& git -C $Source apply --reverse --check --quiet $CachePrefixPatch 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host '[build] applying glimmer-cache-prefix.patch...'
    & git -C $Source apply --whitespace=error-all $CachePrefixPatch
    if ($LASTEXITCODE -ne 0) { throw 'glimmer-cache-prefix.patch failed to apply' }
}
& git -C $Source apply --reverse --check --quiet $KvRowsF16Patch 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host '[build] applying glimmer-v080-kv-rows-f16.patch...'
    & git -C $Source apply --whitespace=error-all $KvRowsF16Patch
    if ($LASTEXITCODE -ne 0) { throw 'glimmer-v080-kv-rows-f16.patch failed to apply' }
}
& git -C $Source apply --reverse --check --quiet $MmqRequantPatch 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host '[build] applying glimmer-v080-mmq-requant-q8.patch...'
    & git -C $Source apply --whitespace=error-all $MmqRequantPatch
    if ($LASTEXITCODE -ne 0) { throw 'glimmer-v080-mmq-requant-q8.patch failed to apply' }
}
& git -C $Source apply --reverse --check --quiet $DflashSchedPatch 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host '[build] applying glimmer-v080-dflash-sched-fix.patch...'
    & git -C $Source apply --whitespace=error-all $DflashSchedPatch
    if ($LASTEXITCODE -ne 0) { throw 'glimmer-v080-dflash-sched-fix.patch failed to apply' }
}
$specAdaptMarker = (Test-Path -LiteralPath (Join-Path $Source 'tools\server\adaptive-dflash.h')) -and
    (Select-String -LiteralPath (Join-Path $Source 'tools\server\server-context.cpp') -Pattern 'GLIMMER_SPEC_ADAPT_DFLASH' -Quiet)
if (-not $specAdaptMarker) {
    Write-Host '[build] applying glimmer-v080-spec-adapt.patch...'
    & git -C $Source apply --whitespace=error-all $SpecAdaptPatch
    if ($LASTEXITCODE -ne 0) { throw 'glimmer-v080-spec-adapt.patch failed to apply' }
}
& git -C $Source apply --reverse --check --quiet $W8a8DirectPackPatch 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host '[build] applying glimmer-w8a8-direct-pack.patch...'
    & git -C $Source apply --whitespace=error-all $W8a8DirectPackPatch
    if ($LASTEXITCODE -ne 0) { throw 'glimmer-w8a8-direct-pack.patch failed to apply' }
}
& git -C $Source apply --reverse --check --quiet $SfxLongPromptPatch 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host '[build] applying glimmer-sfx-long-prompt.patch...'
    & git -C $Source apply --whitespace=error-all $SfxLongPromptPatch
    if ($LASTEXITCODE -ne 0) { throw 'glimmer-sfx-long-prompt.patch failed to apply' }
}
& git -C $Source apply --reverse --check --quiet $RestorePpPatch 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host '[build] applying glimmer-restore-pp.patch...'
    & git -C $Source apply --whitespace=error-all $RestorePpPatch
    if ($LASTEXITCODE -ne 0) { throw 'glimmer-restore-pp.patch failed to apply' }
}
if (-not (Select-String -LiteralPath (Join-Path $Source 'src\llama-context.cpp') -Pattern 'GLIMMER_RESTORE_PP' -Quiet)) { throw 'glimmer-restore-pp marker missing after patch: src\llama-context.cpp' }
if (-not (Select-String -LiteralPath (Join-Path $Source 'src\llama-context.h') -Pattern 'tree_plan_pending' -Quiet)) { throw 'glimmer-restore-pp marker missing after patch: src\llama-context.h' }
if (-not (Select-String -LiteralPath (Join-Path $Source 'tools\server\server-context.cpp') -Pattern 'has_prefix_cells' -Quiet)) { throw 'v0.7.3 has_prefix_cells marker missing after patch: tools\server\server-context.cpp' }
if (-not (Select-String -LiteralPath (Join-Path $Source 'tools\mtmd\mtmd.cpp') -Pattern 'zero-fallback' -Quiet)) { throw 'v0.7.0 zero-fallback marker missing after patch: tools\mtmd\mtmd.cpp' }
if (Select-String -LiteralPath (Join-Path $Source 'tools\mtmd\mtmd.cpp') -Pattern 'enable_cpu_fallback' -Quiet) { throw 'v0.7.0 enable_cpu_fallback still present in tools\mtmd\mtmd.cpp' }
if (-not (Select-String -LiteralPath (Join-Path $Source 'tools\server\server-context.cpp') -Pattern 'prompt_skips' -Quiet)) { throw 'v0.7.0 SRPF scheduler marker missing after patch: tools\server\server-context.cpp' }
if (-not (Test-Path -LiteralPath (Join-Path $Source 'common\spec-ze.h'))) { throw 'v0.6.0 spec-ze.h missing' }
if (-not (Test-Path -LiteralPath (Join-Path $Source 'common\spec-dfork-pmi.h'))) { throw 'v0.6.0 spec-dfork-pmi.h missing' }
if (-not (Test-Path -LiteralPath (Join-Path $Source 'common\spec-suffix-v5.h'))) { throw 'v0.6.0 spec-suffix-v5.h missing' }
if (-not (Test-Path -LiteralPath (Join-Path $Source 'ggml\src\ggml-cuda\hidraft.cu'))) { throw 'v0.6.0 hidraft.cu missing' }
if (-not (Select-String -LiteralPath (Join-Path $Source 'common\arg.cpp') -Pattern 'prefill-batch-size' -Quiet)) { throw 'v0.6.0 prefill-batch-size option missing' }
if (-not (Select-String -LiteralPath (Join-Path $Source 'common\arg.cpp') -Pattern 'mmproj-vram-swap' -Quiet)) { throw 'v0.6.0 mmproj-vram-swap option missing' }
if (-not (Select-String -LiteralPath (Join-Path $Source 'ggml\src\ggml-cuda\glimmer-prefill-w8a8.cu') -Pattern 'GLIMMER_W8A8_FUSE_DOWN' -Quiet)) { throw 'v0.6.0 W8A8 fused down missing' }
if (-not (Select-String -LiteralPath (Join-Path $Source 'ggml\src\ggml-cuda\smallops.cu') -Pattern 'smallops_attn_q8blk_s1_cascade_shared' -Quiet)) { throw 'v0.6.0 cascade S1 kernel missing' }
if (-not (Select-String -LiteralPath (Join-Path $Source 'src\llama-graph.cpp') -Pattern 'GLIMMER_TREE_MASK_FREE' -Quiet)) { throw 'v0.6.0 mask-free tree attention missing' }
if (-not (Select-String -LiteralPath (Join-Path $Source 'ggml\src\ggml-cuda\bf16.cu') -Pattern 'ggml_nrows\(x\) <= 128' -Quiet)) { throw 'v0.6.0 bf16 128-row fast path missing' }
if (-not (Select-String -LiteralPath (Join-Path $Source 'common\common.cpp') -Pattern 'GLIMMER_PINNED_CACHE_MB' -Quiet)) { throw 'v0.6.0 GLIMMER_PINNED_CACHE_MB handling missing' }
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
    'smallops.cu'             = '8ec42e881b937634655bb0a3d425fdf96b037a112ab052f718efc85d8681b1ae'
    'smallops-fattn.cuh'      = 'dee3f84edc39d33869156f52e44ccd3591124e4219f0a5504d7f2f9d05fc9e52'
    'smallops-kernels.cuh'    = '6dd86d2ccc12110d05d1a94b6ebdfdd7e14931b0be74567a8569383f4fcea3eb'
    'u4.cu'                   = 'bf5901ea81f9b63ad5b630e6b4235795afd465a7d7ae5cac5ba7df04430b5a1f'
    'u4-kernels.cuh'          = '085a9e1d5a84279b8889644b48d0330582652716ce21d13fce15a329cadfe2f2'
    'bf16.cu'                 = '89b5d5b781cdbf6a5260b3e044139b8dd748143fa92700902490f1dcd8ee2b2f'
    'bf16.cuh'                = 'cf27ec022a2b46d4323c87ce1e4135e5716e77c59dea4cfa7eae8239d73a0136'
    'batch-copy.cu'           = 'fce09d1db18d57865eb08871c25f4c8727b4de9ca80859350d88861703df0743'
    'glimmer-prefill-w8a8.cu' = '2845cdbbd42b79de778bc783d8a5a6f9d29f79a1ee86586a1f8913afc6faab5e'
    'hidraft.cu'              = '22bef9623c7ea6ab7cf0846be0c652ae7dac67915776dbd7be8847964d0597a8'
    'hidraft.cuh'             = '7bc92a010a32858c372e96c9eea5083717be45456f4b38c2fa6bf8baee3f00cf'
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
$ccacheArgs = ''
$ccache = Get-Command ccache.exe -ErrorAction SilentlyContinue
if ($ccache) {
    $cc = $ccache.Source
    $ccacheArgs = " -DCMAKE_C_COMPILER_LAUNCHER=`"$cc`" -DCMAKE_CXX_COMPILER_LAUNCHER=`"$cc`" -DCMAKE_CUDA_COMPILER_LAUNCHER=`"$cc`""
    Write-Host "[build] compiler cache: $cc"
}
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
rem Explicit LLAMA_OPENSSL=OFF: GitHub runners have OpenSSL 3 dev files installed, so the default
rem ON links libssl-3-x64.dll/libcrypto-3-x64.dll that are not part of a stock Windows install.
rem Disabling it keeps the release self-contained (no undeclared OpenSSL runtime DLLs; issue #14).
rem Local serving and the Python HTTPS download scripts (stdlib TLS) are unaffected, but
rem llama.cpp's built-in HTTPS/TLS features (--hf-repo, --model-url, HTTPS image_url fetching,
rem and --ssl-* listener flags) are disabled.
"$($vs.CMake)" -S "$Source" -B "$BuildDir" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_AVX512=OFF -DGGML_AVX512_VBMI=OFF -DGGML_AVX512_VNNI=OFF -DGGML_AVX512_BF16=OFF -DGGML_AVX_VNNI=OFF -DLLAMA_OPENSSL=OFF -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$Arch -DCMAKE_CUDA_COMPILER="$CudaHome\bin\nvcc.exe"$ccacheArgs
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
    Write-Host '[build] FAILED; matching error lines:'
    Select-String -LiteralPath $log -Pattern 'error|FAILED|fatal|Exception|not found|No such file' -CaseSensitive:$false |
        Select-Object -Last 30 | ForEach-Object { Write-Host $_.Line }
    Write-Host '[build] last 40 log lines:'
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
