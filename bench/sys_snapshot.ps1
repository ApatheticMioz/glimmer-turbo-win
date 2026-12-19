param(
    [string]$Out = "",
    [string]$Tag = ""
)
$ErrorActionPreference = 'SilentlyContinue'
$g = (& nvidia-smi --query-gpu=timestamp,name,memory.used,memory.free,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit,clocks.current.sm,clocks.current.memory --format=csv,noheader) -join ' | '
$os = Get-CimInstance Win32_OperatingSystem
$ramTotal = [math]::Round($os.TotalVisibleMemorySize / 1MB, 2)
$ramFree = [math]::Round($os.FreePhysicalMemory / 1MB, 2)
$d = Get-PSDrive D
$procs = Get-Process llama-server,tqserve,python,seppia -ErrorAction SilentlyContinue | ForEach-Object {
    [ordered]@{ name = $_.ProcessName; id = $_.Id; ws_mib = [math]::Round($_.WorkingSet64 / 1MB, 1); cpu_s = [math]::Round($_.CPU, 1) }
}
$snap = [ordered]@{
    timestamp = (Get-Date).ToString('yyyy-MM-dd HH:mm:ss K')
    tag = $Tag
    gpu = $g
    ram_free_gib = $ramFree
    ram_visible_gib = $ramTotal
    d_free_gib = [math]::Round($d.Free / 1GB, 2)
    processes = $procs
}
$json = $snap | ConvertTo-Json -Depth 5
Write-Output $json
if ($Out) { Set-Content -LiteralPath $Out -Value $json -Encoding UTF8 }
