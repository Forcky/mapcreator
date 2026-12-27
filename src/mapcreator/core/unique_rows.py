"""`np.unique` over the rows of a table of whole numbers, several times sooner than numpy's own for a million rows."""

from __future__ import annotations

import numpy as np

MOST = 2**63 - 1  # an int64's


def unique_rows(rows: np.ndarray, **wanted) -> np.ndarray | tuple:
    """`np.unique(rows, axis=0, **wanted)`, where `wanted` is `return_index`, `return_inverse` or `return_counts`. Numpy
    sorts the rows themselves; here each is made one number first, in the same order, and those are sorted."""
    if not len(rows):
        return np.unique(rows, axis=0, **wanted)
    code, size = np.zeros(len(rows), np.int64), 1
    for column in rows.T:
        low, high = int(column.min()), int(column.max())
        if size * (high - low + 1) > MOST:  # so far numbered in order, without the gaps
            code = np.unique(code, return_inverse=True)[1]
            size = int(code.max()) + 1
            if size * (high - low + 1) > MOST:
                return np.unique(rows, axis=0, **wanted)
        size *= high - low + 1
        code = code * (high - low + 1) + (column - low)
    _, first, *rest = np.unique(code, **(wanted | {"return_index": True}))
    if wanted.get("return_index"):
        rest = [first, *rest]
    return (rows[first], *rest) if rest else rows[first]
