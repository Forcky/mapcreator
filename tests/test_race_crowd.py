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
