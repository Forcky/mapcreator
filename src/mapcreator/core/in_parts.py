"""Shapely's functions of arrays over all the CPUs a build may use (`cpus.count`)."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import shapely

from mapcreator import cpus

PART_ROWS = 500  # fewer than this to a thread isn't worth starting one
PARTS_EACH = 4  # some rows take longer than others, so a thread that's done takes another part


def in_parts(f: Callable, *arrays: np.ndarray, rows: int = PART_ROWS) -> np.ndarray:
    """`f(*arrays)`, each CPU's thread working on its own runs of the rows, of at least `rows` each (fewer for rows that
    take long). Shapely lets other threads run while GEOS works, and the answer is the same row for row, whatever the
    number of threads."""
    parts = len(arrays[0]) // rows
    n = min(cpus.count(), parts)
    if n < 2:
        return f(*arrays)
    parts = min(parts, PARTS_EACH * n)
    with ThreadPoolExecutor(n) as pool:
        return np.concatenate(list(pool.map(f, *(np.array_split(a, parts) for a in arrays))))


def query(tree: shapely.STRtree, geometries, predicate: str, rows: int = PART_ROWS) -> np.ndarray:
    """`tree.query(geometries, predicate)`, the geometries shared out as `in_parts` shares out rows."""
    def ask(some: np.ndarray, which: np.ndarray) -> np.ndarray:
        mine, found = tree.query(some, predicate=predicate)
        return np.column_stack([which[mine], found])

    geometries = np.asarray(geometries, dtype=object)
    return in_parts(ask, geometries, np.arange(len(geometries)), rows=rows).T
