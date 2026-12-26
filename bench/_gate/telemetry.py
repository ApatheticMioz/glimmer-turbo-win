"""GPU, host-RSS and WDDM memory sampling."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from typing import Any

# ============================================================================
# Telemetry & Deterministic Generators
# ============================================================================

def sample_gpu_vram_mib() -> dict[str, float] | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free,memory.total,utilization.gpu,power.draw",
             "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
        ).strip().splitlines()[0]
        parts = [float(x.strip()) for x in out.split(",")]
        return {
            "vram_used_mib": parts[0],
            "vram_free_mib": parts[1],
            "vram_total_mib": parts[2],
            "gpu_util_pct": parts[3],
            "power_draw_w": parts[4],
        }
    except Exception:
        return None

def sample_host_rss_mib(pid: int | None = None) -> dict[str, float] | None:
    target_pid = pid or os.getpid()
    if os.name == "nt":
        try:
            ps = (
                f"$p = Get-Process -Id {target_pid} -ErrorAction SilentlyContinue; "
                f"if ($p) {{ \"$($p.WorkingSet64),$($p.PrivateMemorySize64)\" }}"
            )
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", ps],
                text=True,
                timeout=4,
            ).strip()
            if "," in out:
                ws, priv = [float(x) for x in out.split(",", 1)]
                return {
                    "working_set_mib": round(ws / (2 ** 20), 2),
                    "private_mib": round(priv / (2 ** 20), 2),
                }
        except Exception:
            return None
    else:
        try:
            status = Path(f"/proc/{target_pid}/status").read_text(encoding="utf-8", errors="ignore")
            m = re.search(r"^VmRSS:\s+(\d+)\s+kB", status, re.M)
            if m:
                return {"working_set_mib": round(int(m.group(1)) / 1024.0, 2)}
        except Exception:
            return None
    return None

def sample_wddm_memory_mib(pid: int | None = None, timeout: float = 12.0) -> dict[str, Any]:
    """Sample Windows WDDM GPU Adapter/Process counters (Dedicated/Shared/Committed/WS).

    On Windows this reads the native ``Win32_PerfFormattedData_GPUPerformanceCounters_*``
    classes: per-adapter Dedicated/Shared/TotalCommitted and per-process (engine PID)
    Dedicated/Shared/Local usage plus process WorkingSet64. Returns a visible error field
    instead of silently returning None when counters are unavailable.
    """
    if os.name != "nt":
        return {"available": False, "error": "Windows WDDM counters unavailable on non-Windows host"}
    pid_arg = int(pid) if pid is not None else -1
    ps = r"""
$ErrorActionPreference = 'SilentlyContinue'
$pidTarget = __PID__
$adapters = @(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory | ForEach-Object {
  @{ name = [string]$_.Name; dedicated = [double]$_.DedicatedUsage; shared = [double]$_.SharedUsage; committed = [double]$_.TotalCommitted }
})
$procRows = @()
if ($pidTarget -gt 0) {
  $procRows = @(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory | Where-Object { $_.Name -like ('pid_' + $pidTarget + '_*') } | ForEach-Object {
    @{ name = [string]$_.Name; dedicated = [double]$_.DedicatedUsage; shared = [double]$_.SharedUsage; local = [double]$_.LocalUsage }
  })
}
$proc = if ($pidTarget -gt 0) { Get-Process -Id $pidTarget -ErrorAction SilentlyContinue } else { $null }
$wsBytes = if ($proc) { [double]$proc.WorkingSet64 } else { 0 }
$out = @{ adapters = $adapters; process = $procRows; process_working_set_bytes = $wsBytes }
$out | ConvertTo-Json -Compress -Depth 6
""".replace("__PID__", str(pid_arg))
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", ps],
            text=True,
            timeout=timeout,
            stderr=subprocess.DEVNULL,
        ).strip()
        raw = json.loads(out)
        def _mib(v: Any) -> float:
            return round(float(v or 0.0) / (1024.0 * 1024.0), 2)
        adapters_raw = raw.get("adapters") or []
        if isinstance(adapters_raw, dict):
            adapters_raw = [adapters_raw]
        proc_raw = raw.get("process") or []
        if isinstance(proc_raw, dict):
            proc_raw = [proc_raw]
        adapters = [
            {
                "name": str(a.get("name") or ""),
                "dedicated_mib": _mib(a.get("dedicated")),
                "shared_mib": _mib(a.get("shared")),
                "committed_mib": _mib(a.get("committed")),
            }
            for a in adapters_raw if isinstance(a, dict)
        ]
        proc_rows = [
            {
                "name": str(r.get("name") or ""),
                "dedicated_mib": _mib(r.get("dedicated")),
                "shared_mib": _mib(r.get("shared")),
                "local_mib": _mib(r.get("local")),
            }
            for r in proc_raw if isinstance(r, dict)
        ]
        return {
            "available": True,
            "dedicated_mib": round(sum(a["dedicated_mib"] for a in adapters), 2),
            "shared_mib": round(sum(a["shared_mib"] for a in adapters), 2),
            "total_committed_mib": round(sum(a["committed_mib"] for a in adapters), 2),
            "process_dedicated_mib": round(sum(r["dedicated_mib"] for r in proc_rows), 2),
            "process_shared_mib": round(sum(r["shared_mib"] for r in proc_rows), 2),
            "process_local_mib": round(sum(r["local_mib"] for r in proc_rows), 2),
            "process_working_set_mib": _mib(raw.get("process_working_set_bytes")),
            "process_counter_rows": len(proc_rows),
            "adapters": adapters,
        }
    except Exception as e:
        return {"available": False, "error": f"{type(e).__name__}: {e}"}
