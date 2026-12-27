"""Paddocks and access roads (`core.race.paddock`)."""

import numpy as np
import pytest
import shapely

from mapcreator.core import package, race
from mapcreator.core.race import paddock
from mapcreator.core.scene import LocalFrame

HALF_M = 5.0


def context(slope=0.0):
    """A straight road east along n = 0, HALF_M each side, on ground that climbs `slope` to the north."""
    s = np.arange(401.0)
    flat = np.zeros(len(s))
    xy = np.column_stack([s, flat])
    return race.Context(s, xy, flat, flat, flat, flat + HALF_M, flat + HALF_M, flat, flat, LocalFrame(0, 0, 0),
                        lambda e, n: 10.0 + slope * np.asarray(n, dtype=float), 0.0,
                        shapely.LineString(xy).buffer(HALF_M, cap_style="flat"))


def box(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]


def way(i, xy, role="service", **tags):
    return {"id": i, "tags": {"highway": role, **tags}, "role": role, "xy": xy, "meets": []}


def venue(**kw):
    return race.Venue(raceway=1, name="Test", **kw)


FACT = {"source": "a photo", "licence": "CC BY 3.0 AU"}


def test_nothing_mapped_means_no_paddock():
    v, ctx = venue(), context()
    assert paddock.patches(v, ctx) == [] and paddock.plan(v, ctx) == []
    assert paddock.build([], ctx).meshes == []


def test_a_road_s_width_and_surface_come_from_osm_and_a_guess_says_so():
    v = venue(ways=[way(1, [[0, 50], [100, 50]], surface="asphalt", width="6"),
                    way(2, [[0, 80], [100, 80]], surface="gravel", lanes="2"),
                    way(3, [[0, 110], [100, 110]]),
                    way(4, [[50, 50.5], [50, 70]]),  # it meets the sealed one
                    way(5, [[0, 140], [100, 140]], surface="grass")])
    by = {x["id"]: x for x in paddock.ground(v)}
    assert {i: (x["surface"], x["width_m"], x["estimated"]) for i, x in by.items()} == {
        "access_w1": ("asphalt", 6.0, False), "access_w2": ("gravel", 6.0, True),
        "access_w3": ("gravel", paddock.WIDTH_M, True), "access_w4": ("asphalt", paddock.WIDTH_M, True)}


def test_the_venue_s_facts_add_to_the_map_and_put_it_right():
    v = venue(ways=[way(1, [[0, 50], [100, 50]], surface="gravel")],
              facts={"access_roads": [{"way": 1, "width_m": 7.0, **FACT},
                                      {"xy": [[0, 90], [100, 90]], "width_m": 3.0, "surface": "dirt", **FACT}],
                     "paved_areas": [{"xy": box(0, 52, 60, 80), "surface": "asphalt", **FACT}]})
    ctx = context()
    ctx.patches = paddock.patches(v, ctx)
    assert [(p.id, p.key, p.material) for p in ctx.patches] == [
        ("access_w1", "ACCESS", paddock.GRAVEL_ROAD), ("access_1", "ACCESS", paddock.DIRT_ROAD),
        ("paddock_1", "PADDOCK", paddock.SEAL)]  # seal last: it runs on over the gravel
    records = paddock.plan(v, ctx)
    assert [(r["id"], r["licence"], r["estimated"]) for r in records] == [
        ("access_w1", FACT["licence"], False), ("access_1", FACT["licence"], False),
        ("paddock_1", FACT["licence"], False)]
    built = paddock.build(records, ctx)
    assert set(built.materials) == set(built.textures) == {p.material for p in ctx.patches}
    assert built.zones is None


def test_the_raceways_no_layout_drives_are_sealed_where_the_facts_say_so():
    ways = [way(1, [[0, 0], [300, 0.5], [400, 80]], "circuit", highway="raceway"),
            way(2, [[100, 0], [140, 60], [200, 60]], "raceway", highway="raceway"),
            way(3, [[300, 0], [300, -80]], "raceway", highway="raceway", surface="dirt", width="4"),
            way(4, [[350, 60], [390, 60]], "raceway", highway="raceway", disused="yes"),
            way(5, box(0, 60, 40, 90), "raceway", highway="raceway", area="yes")]
    v, ctx = venue(ways=ways), context()
    assert paddock.ground(v, ctx) == [] and paddock.mouths(v, ctx) == []
    v.facts["other_roads"] = {"width_m": 10.0, **FACT}
    by = {x["id"]: (x["surface"], x["width_m"], x["estimated"]) for x in paddock.ground(v, ctx)}
    # The lap's own way as well, from where it leaves the lap.
    assert min(x for x, _ in next(x for x in paddock.ground(v, ctx) if x["id"] == "raceway_w1")["line"].coords) > 295
    assert by == {"raceway_w1": ("asphalt", 10.0, True), "raceway_w2": ("asphalt", 10.0, True),
                  "raceway_w3": ("dirt", 4.0, False)}
    v = venue(ways=ways[1:], facts=v.facts)
    [(side, a, b)] = paddock.mouths(v, ctx)  # the sealed one opens off the edge, the dirt one doesn't
    assert side == "L" and 90 < a < 105 and 105 < b < 120


def test_buildings_stand_on_the_ground_not_the_yard():
    shed = {"id": 9, "tags": {"building": "yes"}, "xy": box(20, 40, 40, 60)}
    v = venue(ways=[way(1, box(0, 30, 60, 70), area="yes", surface="asphalt")], buildings=[shed])
    p, = paddock.patches(v, context())
    assert p.outline.area == pytest.approx(60 * 40 - 20 * 20)


def test_the_yard_comes_to_a_neighbour_s_height(monkeypatch):
    lane = race.Patch("pit", shapely.box(0, 10, 100, 20), lambda e, n: 10.5 + 0 * np.asarray(e), "PITLANE", "road")
    monkeypatch.setattr(paddock, "_others", lambda v, c: [lane])
    v = venue(ways=[way(1, box(0, 20, 100, 60), area="yes", surface="concrete")])
    p, = paddock.patches(v, context())
    n = np.array([20.0, 23.0, 26.0, 50.0])
    assert p.height(n * 0 + 50, n) == pytest.approx([10.5, 10.25, 10.0, 10.0])


def test_a_sharp_dip_is_graded_out_and_a_slope_kept():
    ctx = context(slope=0.08)
    ctx.ground = lambda e, n: 10.0 + 0.08 * np.asarray(n) - 0.27 * np.clip(1 - np.abs(np.asarray(e) - 50) / 6, 0, 1)
    p, = paddock.patches(venue(ways=[way(1, [[0, 50], [100, 50]], surface="asphalt")]), ctx)
    e = np.arange(20.0, 81.0)
    h = p.height(e, np.full(len(e), 50.0))
    assert h[0] == pytest.approx(14.0, abs=0.01) and h.min() > 14.0 - 0.16
    assert np.abs(np.diff(h, 2)).max() < 0.02  # 0.3 g at 12 m/s; ungraded it is 0.09


def test_the_paddock_is_off_the_track_with_the_road_s_grip_and_a_road_on_it_isn_t_raced():
    for key in (paddock.SEALED_KEY, paddock.LOOSE_KEY):
        assert key in package.RACE_SURFACES and key not in package.SEALED_KEYS
