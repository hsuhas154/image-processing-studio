"""Keeping resident memory bounded during long multi-threaded block runs.

glibc decides per allocation whether to take memory from a heap arena or from a dedicated
``mmap``. The threshold between the two is *dynamic*: each time a large mmapped array is freed,
glibc raises the threshold (up to 32 MiB), so later block-sized arrays land in per-thread heap
arenas. Freed heap memory is kept for reuse rather than returned to the operating system, and
with several worker threads the process's resident memory creeps far above the live data
(measured on the full 1.44-gigapixel Pleiades Neo scene: about 6 GB instead of 2 GB).

Fixing the threshold with ``mallopt(M_MMAP_THRESHOLD, 1 MiB)`` disables the dynamic adjustment:
every large array gets its own mapping, which is unmapped and returned to the OS when freed.
Small allocations still use the fast per-thread arenas, so there is no measurable slowdown.
On platforms without glibc this is a no-op.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import sys

__all__ = ["MMAP_THRESHOLD_BYTES", "configure_allocator"]

#: Allocations at least this large are served by mmap and returned to the OS when freed.
MMAP_THRESHOLD_BYTES = 1 << 20

_M_MMAP_THRESHOLD = -3  # glibc malloc.h
_configured = False


def configure_allocator() -> bool:
    """Fix glibc's mmap threshold once per process; return True if it was applied."""
    global _configured
    if _configured:
        return True
    if not sys.platform.startswith("linux"):
        return False
    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6")
        _configured = bool(libc.mallopt(_M_MMAP_THRESHOLD, MMAP_THRESHOLD_BYTES))
    except (OSError, AttributeError):
        return False
    return _configured
