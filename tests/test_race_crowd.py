"""Grandstands (`core.race.stands`) and the crowd (`core.race.crowd`)."""

import numpy as np
import pytest
import shapely

from mapcreator.core import race, spectators
from mapcreator.core.race import crowd, stands
from mapcreator.core.scene import LocalFrame

HALF_M = 5.0
STAND = {"id": 7, "tags": {"building": "grandstand"}, "xy": [[180, 25], [220, 25], [220, 33], [180, 33], [180, 25]]}


def context(barrier=True, ground=None):
    """A straight road east along n = 0 with a barrier 12 m north of its middle, on ground that climbs behind it."""
    s = np.arange(401.0)
    flat = np.zeros(len(s))
    xy = np.column_stack([s, flat])
    ctx = race.Context(s, xy, flat, flat, flat, flat + HALF_M, flat + HALF_M, flat, flat, LocalFrame(0, 0, 0),
                       ground or (lambda e, n: 0 * np.asarray(e) + np.clip((np.asarray(n, float) - 12) * 0.1, 0, 3)),
                       0.0, shapely.LineString(xy).buffer(HALF_M, cap_style="flat"))
    if barrier:
        ctx.records["barriers"] = [{"line": [[0, 12], [400, 12]]}]
    return ctx


def path(y, i=1, **tags):
    return {"id": i, "tags": {"highway": "footway", **tags}, "xy": [[50, y], [350, y]]}


def venue(**kw):
    return race.Venue(raceway=1, name="Test", **kw)


def people(groups):
    return np.vstack([g.people for g in groups]) if groups else np.zeros((0, 3))


def test_nobody_stands_where_nothing_says_people_go():
    assert crowd.place(venue(), context(), crowd.Surroundings()) == []


def test_nobody_stands_with_no_barrier_before_them():
    assert crowd.place(venue(paths=[path(30)]), context(barrier=False), crowd.Surroundings()) == []


def test_the_crowd_stands_by_a_path_behind_the_barrier():
    ctx = context()
    groups = crowd.place(venue(paths=[path(30), path(-30, 2)]), ctx, crowd.Surroundings())
    p = people(groups)
    assert 0 < len(p) <= crowd.CROWD_MAX and all(g.kind == "bank" and g.side == "L" for g in groups)
    assert (p[:, 1] >= HALF_M + crowd.SET_BACK_M).all() and (p[:, 1] <= 30 + crowd.PATH_REACH_M).all()
    assert p[:, 2] == pytest.approx(ctx.ground(p[:, 0], p[:, 1]))
    for g in groups:
        assert (np.sin(g.facing) < 0.5).all()  # towards the road, or along it
        q = shapely.points(g.people[:, :2])
        assert np.triu(shapely.distance(q[:, None], q[None]) < crowd.PERSON_APART_M, 1).sum() == 0
    again = people(crowd.place(venue(paths=[path(30), path(-30, 2)]), context(), crowd.Surroundings()))
    assert (again == p).all()


def test_a_path_on_the_other_side_of_a_building_or_on_a_bridge_brings_nobody():
    wall = {"id": 3, "tags": {"building": "yes"}, "xy": [[0, 52], [400, 52], [400, 54], [0, 54], [0, 52]]}
    p = people(crowd.place(venue(paths=[path(60)], buildings=[wall]), context(), crowd.Surroundings()))
    assert (p[:, 1] > 54).all()
    assert crowd.place(venue(paths=[path(30, bridge="yes")]), context(), crowd.Surroundings()) == []


def test_the_crowd_keeps_off_yards_trees_and_what_is_built():
    ctx = context()
    yard = shapely.box(100, 20, 200, 60)
    ctx.patches = [race.Patch("yard", yard, ctx.ground, "PADDOCK", "paddock_seal")]
    ctx.zones = {"marshal_posts": shapely.box(210, 14, 230, 40)}
    trunks = np.array([[x, y] for x in range(240, 300, 6) for y in range(14, 60, 6)], dtype=float)
    near = crowd.Surroundings(built=[shapely.box(300, 14, 320, 60)], trunks=trunks)
    p = shapely.points(people(crowd.place(venue(paths=[path(30)]), ctx, near))[:, :2])
    assert len(p) and (shapely.distance(p, yard) >= crowd.ROAD_CLEAR_M).all()
    assert (shapely.distance(p, ctx.zones["marshal_posts"]) >= crowd.BUILT_CLEAR_M).all()
    assert (shapely.distance(p, near.built[0]) >= crowd.BUILT_CLEAR_M).all()
    assert (shapely.distance(p, shapely.MultiPoint(trunks)) >= spectators.TRUNK_CLEAR_M).all()


def test_nobody_stands_below_the_road_or_on_a_steep_bank():
    low = context(ground=lambda e, n: 0 * np.asarray(e) - np.where(np.asarray(n) > 12, 3.0, 0.0))
    steep = context(ground=lambda e, n: 0 * np.asarray(e) + np.maximum(np.asarray(n, float) - 12, 0) * 0.6)
    for ctx in (low, steep):
        assert crowd.place(venue(paths=[path(30)]), ctx, crowd.Surroundings()) == []


def test_a_viewing_area_from_the_facts_needs_no_path():
    area = {"xy": [[100, 16], [200, 16], [200, 26], [100, 26]], "source": "a photo", "licence": "CC BY"}
    p = people(crowd.place(venue(facts={"viewing_areas": [area]}), context(), crowd.Surroundings()))
    assert len(p) and (p[:, 0] >= 100).all() and (p[:, 0] <= 200).all() and (p[:, 1] <= 26).all()


def test_only_a_mapped_grandstand_near_the_road_is_built():
    house = {**STAND, "id": 8, "tags": {"building": "yes"}}
    far = {**STAND, "id": 9, "xy": [[x, y + 200] for x, y in STAND["xy"]]}
    r, = stands.plan(venue(buildings=[STAND, house, far]), context())
    assert (r["way"], r["rows"], r["roof"]) == (7, 10, False) and r["estimated"]
    assert np.asarray(r["front"])[:, 1] == pytest.approx([25, 25])  # it faces the track
    assert stands.plan(venue(buildings=[{**STAND, "tags": {"building": "grandstand", "covered": "yes"}}]),
                       context())[0]["roof"]


def test_a_stand_is_solid_wound_outwards_and_its_rows_climb_away_from_the_track():
    ctx = context()
    records = stands.plan(venue(buildings=[{**STAND, "tags": {"building": "grandstand", "covered": "yes"}}]), ctx)
    built = stands.build(records, ctx)
    assert [m.name for m in built.meshes if not m.renderable] == ["1WALL_STANDS"]
    assert {m.material for m in built.meshes} == set(built.materials) == set(built.textures)
    assert built.zones.area == pytest.approx(40 * 8)
    for m in built.meshes:
        m.validate()
        t = m.positions.astype(float)[m.triangles]
        face = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        assert ((face * m.normals[m.triangles].sum(axis=1)).sum(axis=1) >= 0).all(), m.name
    p = stands.places(records[0], ctx, 0.6)
    back = np.argsort(p[:, 1], kind="stable")
    assert (np.diff(p[back, 2]) >= -1e-9).all() and shapely.contains_xy(built.zones, p[:, 0], p[:, 1]).all()
    assert np.ptp(p[:, 2]) == pytest.approx(9 * stands.RISE_M)


def ring(radius=200.0):
    """A round track, driven anticlockwise, with a wall 9 m out from its middle."""
    s = np.arange(0.0, 2 * np.pi * radius)
    a = s / radius
    xy = radius * np.column_stack([np.cos(a), np.sin(a)])
    xy[-1], flat = xy[0], np.zeros(len(s))
    ctx = race.Context(s, xy, flat, a + np.pi / 2, flat + 1 / radius, flat + HALF_M, flat + HALF_M, flat, flat,
                       LocalFrame(0, 0, 0), lambda e, n: 0 * np.asarray(e), 0.0, shapely.LinearRing(xy).buffer(HALF_M))
    ctx.records["barriers"] = [{"line": (xy * (radius + 9) / radius).tolist()}]
    return ctx


def arc(inner, outer, first, last, i=7, **tags):
    a = np.radians(np.linspace(first, last, 30))
    xy = np.vstack([r * np.column_stack([np.cos(b), np.sin(b)]) for r, b in ((inner, a), (outer, a[::-1]))])
    return {"id": i, "tags": {"building": "grandstand", **tags}, "xy": [*xy.tolist(), xy[0].tolist()]}


@pytest.mark.parametrize("first", [30, -50])  # the second lies over the lap's join
def test_a_stand_that_bends_with_the_track_is_built_in_pieces_along_it(first):
    ctx, stand = ring(), arc(207, 235, first, first + 100)
    records = stands.plan(venue(buildings=[stand]), ctx)
    areas = [stands._area(r["front"], r["splay"], r["depth_m"]) for r in records]
    whole = shapely.union_all(areas)
    assert len(records) > 4 and [r["piece"] for r in records] == list(range(len(records)))
    assert whole.intersection(shapely.Polygon(stand["xy"])).area > 0.85 * shapely.Polygon(stand["xy"]).area
    assert whole.area == pytest.approx(sum(a.area for a in areas), rel=0.01)  # side by side, not over each other
    fronts = np.array([r["front"] for r in records])
    # Behind the wall, though its outline starts before it; the wall is the road's shape and a piece is straight.
    assert np.hypot(*fronts.reshape(-1, 2).T) == pytest.approx(209 + stands.FENCE_ROOM_M, abs=0.1)
    ends = {tuple(np.round(p, 1)) for p in fronts[:, 0]} & {tuple(np.round(p, 1)) for p in fronts[:, 1]}
    assert len(ends) == len(records) - 1  # each shares its ends with its neighbours
    built = stands.build(records, ctx)
    for m in built.meshes:
        m.validate()
        t = m.positions.astype(float)[m.triangles]
        face = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        assert ((face * m.normals[m.triangles].sum(axis=1)).sum(axis=1) >= 0).all(), m.name
        assert np.linalg.norm(m.normals, axis=1) == pytest.approx(1)
    seats = np.vstack([stands.places(r, ctx, 0.6) for r in records])
    assert shapely.contains_xy(built.zones.buffer(0.01), seats[:, 0], seats[:, 1]).all()


def test_a_stand_inside_a_bend_narrows_to_its_back_and_one_behind_another_starts_there():
    ctx = ring()
    inside = stands.plan(venue(buildings=[arc(150, 188, 20, 120)]), ctx)
    assert inside and all(r["splay"][0] > r["splay"][1] for r in inside)
    near, far = arc(212, 230, 20, 120), arc(222, 250, 20, 120, 8)
    records = stands.plan(venue(buildings=[far, near]), ctx)
    assert [r["way"] for r in records] == sorted((r["way"] for r in records), reverse=True)  # as they're mapped
    a, b = (shapely.union_all([stands._area(r["front"], r["splay"], r["depth_m"]) for r in records if r["way"] == w])
            for w in (7, 8))
    assert a.area > 0 and b.area > 0 and a.intersection(b).area < 0.03 * b.area


def test_stair_towers_and_a_step_in_the_front():
    ctx = ring()
    a = np.radians(np.linspace(20, 120, 401))
    out = np.where((np.arange(401) // 10) % 4 == 2, 238.0, 230.0)  # a tower 9 m wide in every 35 m
    front = np.where(a < np.radians(60), 214.0, 221.0)
    xy = np.vstack([r[:, None] * np.column_stack([np.cos(b), np.sin(b)]) for r, b in ((front, a), (out[::-1], a[::-1]))])
    records = stands.plan(venue(buildings=[{**STAND, "xy": [*xy.tolist(), xy[0].tolist()]}]), ctx)
    assert {r["rows"] for r in records} <= {10, 11, 19, 20}
    assert {round(float(np.hypot(*r["front"][0]))) for r in records} == {214, 221}


def test_a_stand_as_high_as_the_map_says_and_one_that_is_mapped_as_something_else():
    r, = stands.plan(venue(buildings=[{**STAND, "tags": {"building": "grandstand", "height": "6"}}]), context())
    assert stands.FRONT_M + (r["rows"] - 1) * r["rise_m"] == pytest.approx(6, abs=0.01)
    assert np.ptp(stands.places(r, context(), 0.6)[:, 2]) == pytest.approx(9 * r["rise_m"])
    for silly in ("60", "1"):
        r, = stands.plan(venue(buildings=[{**STAND, "tags": {"building": "grandstand", "height": silly}}]), context())
        assert "rise_m" not in r
    house = {**STAND, "tags": {"building": "yes"}}
    r, = stands.plan(venue(buildings=[house], facts={"stands": [{"way": 7, "source": "its seating plan"}]}), context())
    assert r["way"] == 7


def test_a_stand_gets_people_on_its_rows():
    ctx = context()
    ctx.records["stands"] = stands.plan(venue(buildings=[STAND]), ctx)
    groups = crowd.place(venue(), ctx, crowd.Surroundings())
    p = people(groups)
    assert {g.kind for g in groups} == {"stand"} and 0 < len(p) <= crowd.STAND_MAX
    rows = {tuple(np.round(q, 3)) for q in stands.places(ctx.records["stands"][0], ctx, crowd.STAND_APART_M)}
    assert {tuple(np.round(q, 3)) for q in p} <= rows
    assert all((np.sin(g.facing) < 0.5).all() for g in groups)
    assert len(spectators.build(groups, ctx.frame)) == len(groups)  # with no tape
