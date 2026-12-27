"""Unique rows of whole numbers (`core.unique_rows`): numpy's own answer, whatever the numbers."""

import numpy as np
import pytest

from mapcreator.core.unique_rows import unique_rows

RNG = np.random.default_rng(4)
FAR = np.array([[-2**62, 5], [2**62, 5], [2**62, -5], [-2**62, 5]])
TABLES = {
    "few apart": RNG.integers(-3, 4, (500, 2)),
    "in millimetres over 40 km": RNG.integers(0, (4, 3, 2), (900, 3)) * (13_000_000, 9_000_000, 700_000) - 5,
    "too far apart to number": np.vstack([FAR, FAR + 1]),
    "the ends of an int64": np.array([[np.iinfo(np.int64).min, 1], [np.iinfo(np.int64).max, 1], [0, 0], [0, 0]]),
    "one": np.array([[7, 7, 7]]),
    "none": np.zeros((0, 2), np.int64),
}


@pytest.mark.parametrize("table", TABLES.values(), ids=TABLES)
@pytest.mark.parametrize("wanted", [{}, {"return_inverse": True}, {"return_inverse": True, "return_counts": True},
                                    {"return_index": True}, {"return_index": True, "return_inverse": True}])
def test_the_rows_their_order_inverse_and_counts_are_numpy_s(table, wanted):
    want, got = np.unique(table, axis=0, **wanted), unique_rows(table, **wanted)
    if not wanted:
        want, got = (want,), (got,)
    assert len(want) == len(got)
    for a, b in zip(want, got):
        np.testing.assert_array_equal(a.reshape(b.shape), b)
        assert a.dtype == b.dtype
