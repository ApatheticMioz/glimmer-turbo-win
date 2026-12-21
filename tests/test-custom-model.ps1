#requires -Version 5.1
# Run from a Windows PowerShell prompt. No CUDA installation or weights required.
$ErrorActionPreference = 'Stop'
$launcher = Join-Path (Split-Path -Parent $PSScriptRoot) 'scripts\start.ps1'
$powershell = Join-Path $env:WINDIR 'System32\WindowsPowerShell\v1.0\powershell.exe'
$compiler = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
$tempRoot = [IO.Path]::GetFullPath([IO.Path]::GetTempPath())
$testRoot = Join-Path $tempRoot "glimmer launcher tests $([guid]::NewGuid())"

function Assert-Arguments {
    param([string[]]$Actual, [string]$Flag, [string]$Value)
    $index = [Array]::IndexOf($Actual, $Flag)
    if ($index -lt 0 -or ($Value -and $Actual[$index + 1] -cne $Value)) {
        throw "Expected argument '$Flag $Value'. Got $($Actual -join ' | ')"
    }
}

function Assert-NoArguments {
    param([string[]]$Actual, [string[]]$Flags)
    foreach ($flag in $Flags) {
        if ($Actual -contains $flag) { throw "Unexpected argument '$flag'" }
    }
}

function Invoke-TestLauncher {
    param([string[]]$Options, [string]$ExpectedError)
    $ErrorActionPreference = 'Continue'
    $output = & $powershell -NoProfile -ExecutionPolicy Bypass -File $launcher -BuildDir $build -ModelsDir $models -SkipGuard @Options 2>&1
    $exitCode = $LASTEXITCODE
    $argv = @($output | Where-Object { $_ -is [string] -and $_.StartsWith('ARG=') } | ForEach-Object { $_.Substring(4) })
    if ($ExpectedError) {
        # PowerShell 5.1 can wrap even basenames in paths.
        $diagnostic = "$output" -replace '\s', ''
        if ($exitCode -eq 0 -or $argv.Count -ne 0 -or $diagnostic -notlike "*$($ExpectedError -replace '\s', '')*") {
            throw "Expected pre-launch rejection containing '$ExpectedError'. Got exit $exitCode and output $output"
        }
    } elseif ($exitCode -ne 0 -or $argv.Count -eq 0) {
        throw "Expected the server stub to start. Got exit $exitCode and output $output"
    } else {
        $argv
    }
}

$null = New-Item -ItemType Directory -Path $testRoot
try {
    $build = Join-Path $testRoot 'build'
    $bin = Join-Path $build 'bin'
    $models = Join-Path $testRoot 'model files'
    $null = New-Item -ItemType Directory -Path $bin, $models
    $source = Join-Path $testRoot 'stub.cs'
    @'
class ArgvStub {
    static void Main(string[] args) {
        foreach (string arg in args) System.Console.WriteLine("ARG=" + arg);
    }
}
'@ | Set-Content -LiteralPath $source -Encoding Ascii
    & $compiler /nologo "/out:$(Join-Path $bin 'llama-server.exe')" $source
    if ($LASTEXITCODE -ne 0) { throw 'Could not compile the test server stub' }

    foreach ($name in 'cublas64_stub.dll', 'cublasLt64_stub.dll', 'cudart64_stub.dll') {
        [IO.File]::WriteAllBytes((Join-Path $bin $name), [byte[]]@())
    }
    $metaTarget = Join-Path $models 'Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf'
    $metaDraft = Join-Path $models 'dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf'
    $metaProjector = Join-Path $models 'mmproj-Muse-Glimmer-1.5-30B-INT4.gguf'
    $target = Join-Path $models 'custom target.gguf'
    $projector = Join-Path $models 'custom projector.gguf'
    $draft = Join-Path $models 'custom draft.gguf'
    $partial = Join-Path $models 'partial.gguf.part'
    $empty = Join-Path $models 'empty.gguf'
    $missing = Join-Path $models 'missing.gguf'
    $header = [byte[]]@(71, 71, 85, 70, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    foreach ($path in $metaTarget, $metaDraft, $metaProjector, $target, $projector, $draft, $partial) {
        [IO.File]::WriteAllBytes($path, $header)
    }
    [IO.File]::WriteAllBytes($empty, [byte[]]@())

    $argv = @(Invoke-TestLauncher)
    Assert-Arguments $argv '-m' $metaTarget
    Assert-Arguments $argv '--model-draft' $metaDraft
    Assert-Arguments $argv '--mmproj' $metaProjector
    Assert-Arguments $argv '--chat-template-file' (Join-Path (Split-Path -Parent $PSScriptRoot) 'config\glimmer-compat.jinja')
    Assert-Arguments $argv '--spec-type' 'draft-dflash'
    Assert-Arguments $argv '--no-mmproj-offload'
    Assert-Arguments $argv '-c' '1048576'
    Assert-Arguments $argv '-np' '8'

    # batch128 must still start with only the target and projector in ModelsDir.
    [IO.File]::Delete($metaDraft)
    $argv = @(Invoke-TestLauncher @('-Mode', 'batch128'))
    Assert-Arguments $argv '-m' $metaTarget
    Assert-Arguments $argv '--mmproj' $metaProjector
    Assert-Arguments $argv '-np' '128'
    Assert-NoArguments $argv @('--model-draft', '--spec-type')

    $argv = @(Invoke-TestLauncher @('-ModelPath', $target))
    Assert-Arguments $argv '-m' $target
    Assert-NoArguments $argv @('--model-draft', '--spec-type', '--mmproj', '--image-max-tokens', '--no-mmproj-offload')

    $argv = @(Invoke-TestLauncher @('-ModelPath', $target, '-MmprojPath', $projector))
    Assert-Arguments $argv '--mmproj' $projector
    Assert-NoArguments $argv @('--model-draft', '--spec-type')

    $argv = @(Invoke-TestLauncher @('-ModelPath', $target, '-DraftPath', $draft))
    Assert-Arguments $argv '--model-draft' $draft
    Assert-Arguments $argv '--spec-type' 'draft-dflash'
    Assert-NoArguments $argv @('--mmproj', '--image-max-tokens', '--no-mmproj-offload')

    $argv = @(Invoke-TestLauncher @('-ModelPath', $target, '-DraftPath', $draft, '-MmprojPath', $projector))
    Assert-Arguments $argv '--model-draft' $draft
    Assert-Arguments $argv '--mmproj' $projector

    foreach ($path in $missing, $empty, $partial) {
        Invoke-TestLauncher @('-ModelPath', $path) ([IO.Path]::GetFileName($path))
    }
    Invoke-TestLauncher @('-ModelPath', $target, '-DraftPath', $missing) 'missing.gguf'
    Invoke-TestLauncher @('-ModelPath', $target, '-MmprojPath', $missing) 'missing.gguf'
    Invoke-TestLauncher @('-ModelPath', $target, '-Mode', 'batch128', '-DraftPath', $draft) '-Mode batch128 does not support -DraftPath'
    Invoke-TestLauncher @('-ModelPath', $target, '-GpuVision') 'Supply -MmprojPath to use -GpuVision'
    Write-Host 'Launcher regression tests passed.'
} finally {
    $resolvedTestRoot = (Resolve-Path -LiteralPath $testRoot).Path
    if ([IO.Path]::GetDirectoryName($resolvedTestRoot) -eq $tempRoot.TrimEnd('\') -and $resolvedTestRoot -eq $testRoot) {
        Remove-Item -LiteralPath $resolvedTestRoot -Recurse -Force
    }
}
