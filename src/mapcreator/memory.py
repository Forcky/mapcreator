"""Hands freed memory back to the system.

A process keeps what it frees, in case it asks again, and a build frees far more than it holds: after the mesh and
scenery stages of a 63 km road it kept 1.7 GB with nothing in it, under everything the later stages needed (27 Dec 2026).
So the runner hands it back as each stage ends, and the terrain does after its triangulation, which takes a gigabyte of
small pieces and is finished with them at once.
"""

from __future__ import annotations

import ctypes
import functools
import sys
from collections.abc import Callable


def give_back() -> None:
    """Hand this process's freed memory back, where the C library can (glibc's, on Linux); elsewhere nothing."""
    trim = _malloc_trim()
    if trim is not None:
        trim(0)


def peak() -> int | None:
    """The most memory this process has held at once, in bytes, where the system says (Linux)."""
    try:
        with open("/proc/self/status", encoding="ascii") as f:
            return next(int(line.split()[1]) * 1024 for line in f if line.startswith("VmHWM:"))
    except (OSError, StopIteration):
        return None


@functools.cache
def _malloc_trim() -> Callable[[int], int] | None:
    if not sys.platform.startswith("linux"):
        return None
    try:
        return ctypes.CDLL(None).malloc_trim
    except (OSError, AttributeError):  # another C library (musl)
        return None
