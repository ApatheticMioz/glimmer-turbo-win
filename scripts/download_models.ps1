#requires -Version 5.1
<# Download and SHA-256 verify Meta's official Muse Glimmer 1.5 INT4 Q4_K target, DFlash-2 drafter and INT4 vision projector. #>
param(
    [string]$ModelsDir = '',
    [int]$Threads = 16,
    [string]$Python = ''
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
if (-not $ModelsDir) { $ModelsDir = Join-Path $Root 'models' }
New-Item -ItemType Directory -Force $ModelsDir | Out-Null
$Rev = '916bf4e6737f6e99751310a7d4c569f21da516aa'
$Base = "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/$Rev"
$Files = @(
    @{ Name = 'Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf';      Size = 15686273440; Sha = 'ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91' },
    @{ Name = 'dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf'; Size = 1883980192;  Sha = 'f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2' },
    @{ Name = 'mmproj-Muse-Glimmer-1.5-30B-INT4.gguf';    Size = 1664293760;  Sha = '7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827' }
)
if (-not $Python) {
    $cmd = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($cmd) { $Python = $cmd.Source }
}
foreach ($f in $Files) {
    $dest = Join-Path $ModelsDir $f.Name
    if ($Python) {
        & $Python (Join-Path $PSScriptRoot 'fetch_file.py') "$Base/$($f.Name)" $dest $f.Size $f.Sha $Threads
        if ($LASTEXITCODE -ne 0) { throw "download/verify failed for $($f.Name)" }
    } else {
        if (-not (Test-Path $dest) -or (Get-Item $dest).Length -ne $f.Size -or (Get-FileHash $dest -Algorithm SHA256).Hash.ToLower() -ne $f.Sha) {
            Write-Host "[models] curl download $($f.Name)..."
            & curl.exe -fL --retry 5 --retry-delay 2 -C - -o $dest "$Base/$($f.Name)"
            if ($LASTEXITCODE -ne 0) { throw "curl failed for $($f.Name)" }
            $got = (Get-FileHash -LiteralPath $dest -Algorithm SHA256).Hash.ToLower()
            if ($got -ne $f.Sha) { throw "SHA-256 mismatch for $($f.Name): expected $($f.Sha) got $got" }
        }
        Write-Host "[models] OK $($f.Name)"
    }
}
Write-Host "[models] All verified in $ModelsDir"
