"""Run a script in-process, then report this process's own peak working set.

Cross-process memory queries are unreliable in some sandboxes, so the stage
measures itself. Stdlib only (ctypes), usable from any venv:

    python run_and_report.py path\\to\\stage.py --stage-args ...
"""

import ctypes
import os
import runpy
import sys
from ctypes import wintypes


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


_k32 = ctypes.windll.kernel32
_k32.GetCurrentProcess.restype = wintypes.HANDLE
_k32.K32GetProcessMemoryInfo.argtypes = [
    wintypes.HANDLE,
    ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
    wintypes.DWORD,
]
_k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL


def memory_mb():
    c = PROCESS_MEMORY_COUNTERS()
    c.cb = ctypes.sizeof(c)
    if not _k32.K32GetProcessMemoryInfo(_k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
        return None, None
    return c.WorkingSetSize / 2**20, c.PeakWorkingSetSize / 2**20


def main():
    script, *argv = sys.argv[1:]
    sys.argv = [script, *argv]
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
    try:
        runpy.run_path(script, run_name="__main__")
    finally:
        rss, peak = memory_mb()
        fmt = lambda v: "?" if v is None else f"{v:.1f}"
        print(f"[rss] rss_mb={fmt(rss)} peak_wset_mb={fmt(peak)}", file=sys.stderr)


if __name__ == "__main__":
    main()
