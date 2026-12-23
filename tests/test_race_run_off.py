"""Gravel traps and sealed run-off (`core.race.run_off`)."""

import json

import numpy as np
import pytest
import shapely

from mapcreator.core import race
from mapcreator.core.race import run_off
from mapcreator.core.scene import LocalFrame
from mapcreator.providers import venues

HALF_M = 5.0


def context(length=400.0, slope=0.0):
    """A straight road east along n = 0, HALF_M each side, on ground that climbs `slope` to the north."""
    s = np.arange(length + 1)
    flat = np.zeros(len(s))
    xy = np.column_stack([s, flat])
    return race.Context(s, xy, flat, flat, flat, flat + HALF_M, flat + HALF_M, flat, flat, LocalFrame(0, 0, 0),
                        lambda e, n: 10.0 + slope * np.asarray(n, dtype=float), 0.0,
                        shapely.LineString(xy).buffer(HALF_M, cap_style="flat"))


def box(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]


def area(i, xy, **tags):
    return {"id": i, "tags": tags or {"natural": "sand"}, "xy": xy}


def venue(**kw):
    return race.Venue(raceway=1, name="Test", **kw)


def test_nothing_mapped_means_no_traps():
    v, ctx = venue(), context()
    assert run_off.patches(v, ctx) == [] and run_off.plan(v, ctx) == []
    assert run_off.build([], ctx).zones is None


def test_which_osm_areas_are_traps():
    far = area(3, box(100, 40, 150, 60))
    car_park = area(4, box(100, 10, 150, 30), amenity="parking", surface="gravel")
    grass = area(5, box(100, 10, 150, 30), landuse="grass")
    speck = area(6, box(300, 10, 305, 15))
    v = venue(areas=[area(1, box(100, 10, 150, 30)), area(2, box(200, -30, 250, -10), surface="gravel"),
                     far, car_park, grass, speck])
    assert [p.id for p in run_off.patches(v, context())] == ["trap_w1", "trap_w2"]


def test_a_trap_keeps_a_verge_and_stays_off_the_pit_lane():
    lane = {"id": 9, "tags": {"width": "6"}, "role": "pit_lane", "xy": [[0, 25], [400, 25]], "meets": []}
    p, = run_off.patches(venue(areas=[area(1, box(100, 0, 150, 40))], ways=[lane]), context())[:1]
    assert p.outline.bounds == pytest.approx((100, HALF_M + run_off.VERGE_M, 150, 25 - 3 - run_off.VERGE_M))


@pytest.mark.parametrize("where", ["barriers", "facts"])
def test_a_trap_stops_short_of_a_barrier_and_nothing_is_left_behind_it(where):
    wall = {"id": 7, "tags": {"barrier": "wall"}, "xy": [[50, 20], [200, 20]]}
    kw = {"barriers": [wall]} if where == "barriers" else {"facts": {"barriers": [wall]}}
    found = run_off.patches(venue(areas=[area(1, box(100, 10, 150, 40))], **kw), context())
    assert [p.outline.bounds for p in found] == [pytest.approx((100, 10, 150, 20 - run_off.BARRIER_GAP_M))]


def test_a_trap_mapped_in_both_places_is_built_once():
    fact = {"xy": box(100, 10, 150, 30), "source": "a photo", "licence": "CC BY"}
    v = venue(areas=[area(1, box(100, 10, 150, 30))], facts={"gravel_traps": [fact]})
    assert [p.id for p in run_off.patches(v, context())] == ["trap_w1"]


def test_the_surfaces_start_level_and_the_driven_one_sinks():
    ctx = context(slope=0.05)
    p, = run_off.patches(venue(areas=[area(1, box(100, 10, 150, 30))]), ctx)
    assert (p.key, p.material, p.repeat_m) == ("SAND", "gravel_trap", run_off.TRAP_TILE_M)
    e, n = np.array([125.0, 125.0, 125.0, 125.0]), np.array([10.0, 10.5, 13.0, 20.0])
    top, drive, ground = p.height(e, n), p.drive_height(e, n), ctx.ground(e, n)
    assert ground - top == pytest.approx([0, 0.02, 0.02, 0.02])
    assert top - drive == pytest.approx([0, 0.08 * 0.5 / 3, 0.08, 0.08])


def test_a_sealed_run_off_fills_the_ground_to_its_trap():
    ctx = context()
    fact = {"to_area": 1, "source": "news", "licence": "-"}
    v = venue(areas=[area(1, box(100, 9, 150, 30))], facts={"sealed_run_off": [fact]})
    trap, sealed = run_off.patches(v, ctx)
    assert (sealed.id, sealed.key, sealed.drive_height) == ("sealed_1", "RUNOFF", None)
    assert sealed.outline.distance(ctx.tarmac) == 0 and sealed.outline.distance(trap.outline) == 0
    assert sealed.outline.intersection(trap.outline).area == pytest.approx(0, abs=1e-6)
    assert sealed.outline.intersection(ctx.tarmac).area == pytest.approx(0, abs=1e-6)
    assert trap.outline.bounds[1] == pytest.approx(9)  # no verge taken off along the tarmac
    # Planned after the sealed run-off has joined the tarmac, the records are still what was cut.
    ctx.patches, ctx.tarmac = [trap, sealed], shapely.union_all([ctx.tarmac, sealed.outline])
    records = run_off.plan(v, ctx)
    assert [(r["id"], r["kind"], r["estimated"]) for r in records] == [
        ("trap_w1", "gravel_trap", False), ("sealed_1", "sealed_run_off", True)]
    assert records[0]["area_m2"] == pytest.approx(trap.outline.area, abs=0.1) and records[0]["side"] == "L"
    built = run_off.build(json.loads(json.dumps(records)), ctx)
    assert built.zones.area == pytest.approx(trap.outline.area + sealed.outline.area, abs=0.1)
    assert set(built.materials) == set(built.textures) == {"gravel_trap", "run_off"}


def raised_ground():
    """The ground as built falls into a verge at the road's edge and climbs back out to 1 m above the road."""
    ctx = context()
    ctx.z = ctx.z + 10.0
    ctx.ground = lambda e, n: np.interp(np.asarray(n, dtype=float), [5, 7, 9, 40], [10.0, 9.5, 11.0, 11.0])
    return ctx


def test_a_sealed_run_off_climbs_gently_to_the_ground():
    fact = {"source": "news", "licence": "-", "xy": box(100, 5, 150, 15)}
    p, = run_off.patches(venue(facts={"sealed_run_off": [fact]}), raised_ground())
    h = p.height(np.full(41, 125.0), np.linspace(5, 15, 41))
    assert h[0] == pytest.approx(10.0) and h[-1] == pytest.approx(11.0)
    assert (np.diff(h) > 0).all()


def test_a_sealed_run_off_and_its_trap_have_no_ramp():
    """The way a car runs off: no steeper than the climb allowed, and no crest or step where the gravel starts."""
    fact = {"source": "news", "licence": "-", "to_area": 1}
    v = venue(areas=[area(1, box(100, 15, 150, 60))], facts={"sealed_run_off": [fact]})
    trap, sealed = run_off.patches(v, raised_ground())
    n = np.arange(5, 55, 0.5)
    e = np.full(len(n), 125.0)
    for top in (trap.height, trap.drive_height):
        h = np.where(n < 15, sealed.height(e, n), top(e, n))
        slope = np.diff(h) / 0.5
        assert h[0] == pytest.approx(10.0) and h[-1] == pytest.approx(11.0 - (0.02 if top is trap.height else 0.10))
        assert slope.max() <= run_off.CLIMB + 0.01
        assert np.abs(np.diff(slope)).max() < 0.09  # most of it the gravel's own drop at its edge


def test_only_a_trap_with_a_sealed_run_off_is_graded():
    p, = run_off.patches(venue(areas=[area(1, box(100, 10, 150, 40))]), raised_ground())
    assert p.height(125.0, 12.0) == pytest.approx(11.0 - run_off.TOP_DROP_M)


def test_every_corner_of_an_outline_is_curved():
    """An L-shaped trap has an inward corner too."""
    xy = [[100, 10], [150, 10], [150, 25], [120, 25], [120, 40], [100, 40]]
    p, = run_off.patches(venue(areas=[area(1, xy)]), context())
    at = np.array(p.outline.exterior.coords)
    way = np.unwrap(np.arctan2(*np.diff(np.vstack([at, at[1:2]]), axis=0).T[::-1]))
    assert np.degrees(np.abs(np.diff(way))).max() < 25


def test_mapped_corners_are_rounded_and_edges_stay():
    p, = run_off.patches(venue(areas=[area(1, box(100, 10, 150, 30))]), context())
    assert p.outline.bounds == pytest.approx((100, 10, 150, 30), abs=0.01)
    assert not p.outline.covers(shapely.Point(100.2, 10.2)) and p.outline.covers(shapely.Point(102, 12))


def test_a_link_roads_width_comes_from_the_venue():
    lane = {"id": 9, "tags": {}, "role": "link", "xy": [[0, 25], [400, 25]], "meets": []}
    v = venue(areas=[area(1, box(100, 10, 150, 22))], ways=[lane],
              facts={"layouts": [{"way": 9, "key": "b", "name": "B", "width_m": 10.0}]})
    p, = run_off.patches(v, context())
    assert p.outline.bounds[3] == pytest.approx(25 - 5 - run_off.VERGE_M)


def test_a_trap_split_in_two_keeps_its_record():
    lane = {"id": 9, "tags": {}, "role": "link", "xy": [[125, 0], [125, 60]], "meets": []}
    v, ctx = venue(areas=[area(1, box(100, 10, 150, 30))], ways=[lane]), context()
    ctx.patches = run_off.patches(v, ctx)
    assert [r["id"] for r in run_off.plan(v, ctx)] == ["trap_w1", "trap_w1_p2"]


def test_the_gravel_tiles():
    a = np.asarray(run_off.gravel_trap(256), dtype=float).mean(axis=2)
    inside = np.abs(np.diff(a, axis=1)).mean()
    assert np.abs(a[:, 0] - a[:, -1]).mean() < 1.5 * inside
    assert np.abs(a[0] - a[-1]).mean() < 1.5 * np.abs(np.diff(a, axis=0)).mean()


def test_the_two_venues_facts():
    trap, = venues.load(139014945)["gravel_traps"]
    assert shapely.Polygon(trap["outline"]).is_valid
    assert shapely.box(147.29, -42.75, 147.31, -42.74).contains(shapely.Polygon(trap["outline"]))
    sealed, = venues.load(141008363)["sealed_run_off"]
    assert sealed["to_area"] and sealed["estimated"]
