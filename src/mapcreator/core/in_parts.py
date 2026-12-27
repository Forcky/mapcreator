"""Shapely's functions of arrays over all the CPUs a build may use (`cpus.count`)."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from mapcreator import cpus

PART_ROWS = 500  # fewer than this to a thread isn't worth starting one


def in_parts(f: Callable, *arrays: np.ndarray) -> np.ndarray:
    """`f(*arrays)`, each CPU's thread working on its own run of the rows. Shapely lets other threads run while GEOS
    works, and the answer is the same row for row, whatever the number of threads."""
    n = min(cpus.count(), len(arrays[0]) // PART_ROWS)
    if n < 2:
        return f(*arrays)
    with ThreadPoolExecutor(n) as pool:
        return np.concatenate(list(pool.map(f, *(np.array_split(a, n) for a in arrays))))
