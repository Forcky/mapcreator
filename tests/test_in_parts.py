"""Shapely's array functions over several CPUs (`core.in_parts`)."""

from functools import partial

import numpy as np
import pytest
import shapely

from mapcreator import cpus
from mapcreator.core.in_parts import PART_ROWS, in_parts, query


@pytest.mark.parametrize("n", [0, 7, 2 * PART_ROWS - 1, 2 * PART_ROWS, 5 * PART_ROWS + 3])
def test_the_answer_is_that_of_one_call(monkeypatch, n):
    monkeypatch.setattr(cpus, "count", lambda: 4)
    rng = np.random.default_rng(2)
    x, y = rng.uniform(0, 50, (2, n))
    boxes, by = shapely.box(x, y, x + 9, y + 5), rng.uniform(-3, 3, n)
    buffer = partial(shapely.buffer, join_style="mitre")
    assert (shapely.to_wkb(in_parts(buffer, boxes, by)) == shapely.to_wkb(buffer(boxes, by))).all()


def test_an_error_in_one_part_is_raised(monkeypatch):
    monkeypatch.setattr(cpus, "count", lambda: 4)

    def fails(a):
        if a[-1] == 4 * PART_ROWS - 1:
            raise ValueError("the last part")
        return a

    with pytest.raises(ValueError, match="the last part"):
        in_parts(fails, np.arange(4 * PART_ROWS))


def test_a_tree_s_answer_is_that_of_one_query(monkeypatch):
    monkeypatch.setattr(cpus, "count", lambda: 4)
    rng = np.random.default_rng(3)
    tree = shapely.STRtree(shapely.points(rng.uniform(0, 100, (3000, 2))))
    areas = [shapely.Point(*at).buffer(r) for at, r in zip(rng.uniform(0, 100, (37, 2)), rng.uniform(1, 30, 37))]
    found = query(tree, areas, "intersects", rows=1)
    assert (found == tree.query(areas, predicate="intersects")).all() and found.shape[1] > 1000
    assert query(tree, [], "intersects", rows=1).shape == (2, 0)
