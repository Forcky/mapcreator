"""Hedges, walls and fences made up along fields (`core.field_edges`), and what Britain's are (`regions.britain`)."""

from collections import Counter

import numpy as np
import pytest
import shapely

from mapcreator.core import field_edges, grass, mapped_fences
from mapcreator.regions import british_edges
from mapcreator.regions.britain import BRITAIN, _edges

N = 3001
C = {"s": np.arange(N, dtype=float), "xy": np.column_stack([np.arange(N, dtype=float), np.zeros(N)]), "heading": np.zeros(N)}
SEC = {"half_left": np.full(N, 3.2), "half_right": np.full(N, 3.2)}
HEDGES = field_edges.Edges(1.0, ((mapped_fences.HEDGE, 1.0),))


def field(xy):
    return np.full(len(xy), grass.PASTURE)


def plan(edges=HEDGES, classes=field, mapped=(), prints=(), blocked=None, sec=SEC):
    return field_edges.plan(C, sec, edges, classes, list(mapped), list(prints), blocked)


def test_a_field_road_has_a_hedge_down_both_sides_clear_of_its_verge():
    got = plan()
    assert {f.look for f in got} == {mapped_fences.HEDGE} and all(f.made_up for f in got)
    y = np.concatenate([shapely.get_coordinates(f.line)[:, 1] for f in got])
    out = np.abs(y) - 3.2
    assert out.min() > 2.0 and out.max() < 5.5 and (y > 0).any() and (y < 0).any()
    assert sum(f.line.length for f in got) == pytest.approx(2 * (N - 1), rel=0.02)
    assert {f.height_m for f in got} <= {round(h, 2) for h in np.arange(1.3, 1.91, 0.01).round(2)}
    lane = plan(sec={k: np.full(N, 2.0) for k in SEC})
    assert np.abs(shapely.get_coordinates([f.line for f in lane])[:, 1]).max() < 2.0 + 4.4


def test_none_stands_in_a_wood_by_a_house_on_a_bridge_or_beside_a_mapped_one():
    wood = lambda xy: np.where(xy[:, 0] < 1000, grass.FOREST, grass.PASTURE)  # noqa: E731
    house = shapely.box(1500, 10, 1512, 20)
    wall = mapped_fences.Mapped(shapely.LineString([(2000, -7), (2300, -7)]), mapped_fences.STONE)
    bridge = np.zeros(N, bool)
    bridge[2600:2700] = True
    got = shapely.union_all([f.line for f in plan(classes=wood, mapped=[wall], prints=[house, None], blocked=bridge)])
    assert got.bounds[0] >= 990
    assert not got.intersects(shapely.box(1485, 0, 1527, 30)) and got.intersects(shapely.box(1485, -30, 1527, 0))
    assert not got.intersects(shapely.box(1998, -30, 2302, 0)) and got.intersects(shapely.box(1998, 0, 2302, 30))
    assert not got.intersects(shapely.box(2604, -30, 2696, 30))


def test_kinds_come_in_their_shares_and_are_the_same_whichever_way_the_road_runs():
    mixed = field_edges.Edges(0.8, ((mapped_fences.HEDGE, 0.5), (mapped_fences.DRYSTONE, 0.3), (mapped_fences.WIRE, 0.2)))
    metres = Counter()
    for k in range(12):
        moved = C | {"xy": C["xy"] + [0.0, 1000.0 * k]}
        for f in field_edges.plan(moved, SEC, mixed, field, [], []):
            metres[f.look] += f.line.length
    whole = 12 * 2 * (N - 1)
    assert sum(metres.values()) / whole == pytest.approx(0.8, abs=0.1)
    assert metres[mapped_fences.HEDGE] / sum(metres.values()) == pytest.approx(0.5, abs=0.12)
    there = {f.look: 0.0 for f in plan(mixed)}
    for f in plan(mixed):
        there[f.look] += f.line.length
    back = C | {"xy": C["xy"][::-1], "heading": np.full(N, np.pi)}
    again = dict.fromkeys(there, 0.0)
    for f in field_edges.plan(back, SEC, mixed, field, [], []):
        again[f.look] += f.line.length
    assert again == pytest.approx(there, rel=0.05)


def test_britain_has_hedges_in_devon_walls_in_the_dales_fences_on_skye_and_few_of_any_in_the_fens():
    assert len(british_edges.ROWS) == 62 and {len(r.split()) for r in british_edges.ROWS} == {34}
    kinds = lambda p: dict(zip(("any", "hedge", "wall", "fence"), _edges(p)))  # noqa: E731
    devon, dales, skye, fens = (kinds(p) for p in ((-3.9, 50.85), (-2.1, 54.2), (-6.2, 57.4), (0.05, 52.6)))
    assert devon["hedge"] > 0.8 and dales["wall"] > 0.7 and skye["fence"] > 0.8 and fens["any"] < 0.3
    for k in (devon, dales, skye, fens):
        assert k["hedge"] + k["wall"] + k["fence"] == pytest.approx(1.0)
    xy = BRITAIN.to_xy().transform(-1.8, 51.9)  # the Cotswolds, whose walls are of honey-coloured stone
    looks = dict(BRITAIN.field_edges(xy).looks)
    assert set(looks) == {mapped_fences.HEDGE, mapped_fences.DRYSTONE_BUFF, mapped_fences.WIRE}
