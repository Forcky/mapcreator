"""Flag marshal posts beside a race track (`core.race.marshal_posts`)."""

import numpy as np
import pytest
import shapely

from mapcreator.core import marshal_flags, race, spectators
from mapcreator.core.race import marshal_posts as mp
from mapcreator.core.scene import LocalFrame


def oval(straight=300.0, radius=50.0, ground=None, zones=None, start_m=0.0, half=5.0):
    """An oval driven anticlockwise from half way down its southern straight."""
    bend = np.pi * radius
    lap = 2 * (straight + bend)
    n = int(round(lap))
    s = np.linspace(0.0, lap, n + 1)
    xy = np.zeros((n + 1, 2))
    for i, d in enumerate(s):
        x = (d + straight / 2) % lap
        if x < straight:
            xy[i] = x - straight / 2, -radius
        elif x < straight + bend:
            a = (x - straight) / radius
            xy[i] = straight / 2 + radius * np.sin(a), -radius * np.cos(a)
        elif x < 2 * straight + bend:
            xy[i] = straight / 2 - (x - straight - bend), radius
        else:
            a = (x - 2 * straight - bend) / radius
            xy[i] = -straight / 2 - radius * np.sin(a), radius * np.cos(a)
    xy[-1] = xy[0]
    k = np.where((s + straight / 2) % (straight + bend) >= straight, 1 / radius, 0.0)
    step = np.roll(xy[:-1], -1, axis=0) - xy[:-1]
    heading = np.unwrap(np.arctan2(step[:, 1], step[:, 0]))
    heading = np.append(heading, heading[0] + 2 * np.pi)
    flat, wide = np.zeros(n + 1), np.full(n + 1, half)
    return race.Context(s, xy, flat, heading, k, wide, wide, flat, flat, LocalFrame(0, 0, 0),
                        ground or (lambda e, n: 0.0 * np.asarray(e)), start_m,
                        shapely.LineString(xy).buffer(half), race.corners(s, k, start_m), zones=zones or {})


def venue(**kw):
    return race.Venue(1, "Test", **kw)


def test_the_rule_puts_a_post_inside_each_corner_before_its_tightest_place():
    ctx = oval()
    posts = mp.plan(venue(), ctx)
    assert all(p["estimated"] and p["from"] == "rule" and p["side"] == "L" for p in posts)
    for c in ctx.corners:
        assert min(abs(p["d_m"] - (c.apex_m - mp.ENTRY_M)) for p in posts) < 1.0
    for p in posts:
        hut = mp._footprint(ctx, p["e"], p["n"], p["d_m"])
        assert hut.distance(ctx.tarmac) >= mp.ROAD_CLEAR_M


def test_posts_are_never_far_apart():
    posts = mp.plan(venue(), oval(straight=1600.0))
    assert max(p["next_m"] for p in posts) <= mp.SPACING_MAX_M
    assert sum(p["next_m"] for p in posts) == pytest.approx(oval(straight=1600.0).length, abs=1.0)


def test_posts_out_of_sight_of_each_other_get_one_between():
    # A ridge across the middle of the infield and both straights.
    def ridge(e, n):
        return 6.0 * np.exp(-(np.asarray(e, float) / 15.0) ** 2)

    ctx = oval(ground=ridge)
    assert not mp.sees(ctx, (-100.0, 0.0), (100.0, 0.0)) and mp.sees(ctx, (30.0, -40.0), (100.0, 0.0))
    assert len(mp.plan(venue(), ctx)) > len(mp.plan(venue(), oval()))


def test_an_estimated_post_keeps_off_a_steep_bank_where_level_ground_is_near():
    first = mp.plan(venue(), oval())[0]

    def levee(e, n):  # 3 m high across the track, its sides 1 in 2, its middle 4 m past where the post would stand
        return np.clip(3.0 - np.abs(np.asarray(e, float) - first["e"] - 4.0) / 2, 0.0, None)

    ctx = oval(ground=levee)
    post = min(mp.plan(venue(), ctx), key=lambda p: abs(p["d_m"] - first["d_m"]))
    assert mp._fall(ctx, mp._Spot(first["e"], first["n"], first["d_m"], "L")) > mp.FALL_MAX_M
    assert mp._fall(ctx, mp._Spot(post["e"], post["n"], post["d_m"], "L")) <= mp.FALL_MAX_M
    assert 0 < abs(post["d_m"] - first["d_m"]) <= 30.0 and post["side"] == first["side"]

    steep = oval(ground=lambda e, n: 0.6 * np.asarray(e, float))  # nowhere level: where it was
    assert [p["d_m"] for p in mp.plan(venue(), steep)][:1] == [first["d_m"]]


def test_a_post_stands_behind_the_first_barrier():
    ctx = oval()
    ring = shapely.LineString(ctx.xy)
    ctx.zones["barriers"] = ring.buffer(9.0).difference(ring.buffer(8.0))
    posts = mp.plan(venue(), ctx)
    assert posts and all(ring.distance(shapely.Point(p["e"], p["n"])) > 9.0 + mp.HUT_M / 2 for p in posts)


def test_an_estimated_post_keeps_off_osms_ways_and_behind_its_walls():
    ctx = oval()
    ring = shapely.LineString(ctx.xy)
    lane = np.asarray(ring.parallel_offset(14.0, "left").coords).tolist()
    wall = np.asarray(ring.parallel_offset(7.0, "left").coords).tolist()
    ways = [{"id": 1, "role": "circuit", "tags": {}, "xy": ctx.xy.tolist()},
            {"id": 2, "role": "pit_lane", "tags": {}, "xy": lane}]
    posts = mp.plan(venue(ways=ways, barriers=[{"id": 3, "tags": {"barrier": "wall"}, "xy": wall}]), ctx)
    assert posts
    for p in posts:
        hut = mp._footprint(ctx, p["e"], p["n"], p["d_m"])
        assert hut.distance(shapely.LineString(lane)) > mp.WAY_HALF_M
        assert ring.distance(hut) > 7.0  # past the wall on the inside, or outside where there's none


def test_an_estimated_post_keeps_off_a_road_that_leads_on_from_the_lap():
    """The Bend's drift stadium: OSM's own way for the lap ran on past it, and a post stood on that road."""
    ctx = oval()
    first = mp.plan(venue(), ctx)[0]
    road = shapely.LineString([(first["e"] - 20.0, first["n"]), (first["e"] + 20.0, first["n"])]).buffer(5.0)
    ctx.patches = [race.Patch("raceway_w1", road, ctx.ground, "PADDOCK", "asphalt")]
    posts = mp.plan(venue(ways=[{"id": 1, "role": "circuit", "tags": {}, "xy": ctx.xy.tolist()}]), ctx)
    assert posts
    assert all(mp._footprint(ctx, p["e"], p["n"], p["d_m"]).distance(road) > 4.5 for p in posts)


def test_an_estimated_post_keeps_off_a_road_that_goes_under_the_track():
    """The Nordschleife: a post stood on the main road its bridge goes over."""
    ctx = oval()
    first = mp.plan(venue(), ctx)[0]
    ctx.crossing = shapely.Point(first["e"], first["n"]).buffer(4.0)
    posts = mp.plan(venue(), ctx)
    assert posts and all(mp._footprint(ctx, p["e"], p["n"], p["d_m"]).distance(ctx.crossing) > 0.0 for p in posts)


def test_a_real_place_is_kept_and_only_moved_off_the_tarmac():
    facts = {"marshal_posts": [{"number": "2", "xy": [100.0, -36.0], "source": "photo"},
                               {"number": "1", "xy": [20.0, -45.5], "source": "photo"},
                               {"number": "3", "xy": [0.0, 50.0], "source": "photo"}]}
    posts = mp.plan(venue(facts=facts), oval())
    assert [p["number"] for p in posts] == ["1", "2"]  # in the order they're passed; the one mid-road is left out
    assert (posts[1]["e"], posts[1]["n"], posts[1]["moved_m"]) == (100.0, -36.0, 0.0)
    assert 1.0 <= posts[0]["moved_m"] <= mp.MOVE_MAX_M and not posts[0]["estimated"]


def test_a_real_hut_is_nudged_out_of_a_barrier():
    ctx = oval()
    ctx.zones["barriers"] = shapely.box(90.0, -36.0, 110.0, -34.6)
    facts = {"marshal_posts": [{"number": "2", "xy": [100.0, -37.0]}]}
    post, = mp.plan(venue(facts=facts), ctx)
    assert 0.0 < post["moved_m"] <= mp.NUDGE_MAX_M
    assert not mp._footprint(ctx, post["e"], post["n"], post["d_m"]).intersects(ctx.zones["barriers"])
    ctx.zones["barriers"] = shapely.box(80.0, -44.0, 120.0, -30.0)  # no way out: it stays where it was measured
    assert mp.plan(venue(facts=facts), ctx)[0]["moved_m"] == 0.0


def test_a_fact_that_only_knows_the_corner_follows_the_rule():
    ctx = oval()
    c = ctx.corners[0]
    p = ctx.at(c.apex_m)
    facts = {"marshal_posts": [{"number": "4", "xy": [p["e"], p["n"]], "on_road": True}]}
    post, = mp.plan(venue(facts=facts), ctx)
    assert post["number"] == "4" and post["estimated"] and post["side"] == c.inside
    assert post["d_m"] == pytest.approx(c.apex_m - mp.ENTRY_M, abs=1.0)


def test_osm_marshal_buildings_are_used_with_their_numbers():
    def shed(e, n, name):
        return {"id": 7, "tags": {"building": "shed", "name": name},
                "xy": [[e, n], [e + 2, n], [e + 2, n + 2], [e, n + 2], [e, n]]}

    buildings = [shed(0, -40, "Marshal Point 5.2"), shed(50, 38, "Flag Point"), shed(100, 0, "Clubhouse")]
    posts = mp.plan(venue(buildings=buildings), oval())
    assert [p["from"] for p in posts] == ["osm", "osm"] and posts[0]["number"] == "5.2"
    assert posts[1]["number"].startswith("1.")  # unnumbered: by its place between turns


def test_numbers_are_the_turns_and_tenths_between_them():
    ctx = oval()
    a, b = ctx.corners[0].apex_m, ctx.corners[1].apex_m
    assert mp.number(ctx, 0.0) == "0.0"
    assert mp.number(ctx, a) == mp.number(ctx, a - mp.ENTRY_M) == "1.0"
    assert mp.number(ctx, a + 0.55 * (b - a)) == "1.5"
    assert mp.number(ctx, b + 30.0) == "2.0" and mp.number(ctx, b + 60.0) == "2.1"


def test_huts_are_built_on_the_ground_with_solid_boxes():
    ctx = oval(ground=lambda e, n: 10.0 + 0.1 * np.asarray(e, float))
    records = mp.plan(venue(), ctx)
    built = mp.build(records, ctx)
    seen = [m for m in built.meshes if m.renderable]
    solid = [m for m in built.meshes if not m.renderable]
    assert seen and solid and all(m.name.startswith("1WALL_MARSHAL_") for m in solid)
    for m in built.meshes:
        m.validate()
        assert m.material in built.materials
        face = np.cross(m.positions[m.triangles[:, 1]] - m.positions[m.triangles[:, 0]],
                        m.positions[m.triangles[:, 2]] - m.positions[m.triangles[:, 0]])
        assert ((face * m.normals[m.triangles].sum(axis=1)).sum(axis=1) >= 0).all()
    for r in built.records:
        assert r["h"] == pytest.approx(10.0 + 0.1 * r["e"], abs=0.3)
        assert built.zones.contains(shapely.Point(r["e"], r["n"]))


@pytest.mark.parametrize("side", ["L", "R"])
def test_the_sign_reads_the_right_way_from_the_approach(side):
    ctx = oval()
    e, n = ctx.beside(0.0, 12.0 if side == "L" else -12.0)
    record = {"number": "7", "e": e, "n": n, "d_m": 0.0, "side": side}
    built = mp.build([record], ctx)
    m = next(m for m in built.meshes if m.renderable)
    first = mp._cell(mp.COLUMNS, built.textures[mp.TEXTURE].height)
    lo, hi = first.min(axis=0) - 1e-6, first.max(axis=0) + 1e-6
    at = np.flatnonzero(((m.uvs >= lo) & (m.uvs <= hi)).all(axis=1))
    assert len(at) == 4
    # Driven east here, so the cars see it from the west: its left is north (-z in AC), and its top is up.
    assert m.normals[at] == pytest.approx(np.tile([-1.0, 0.0, 0.0], (4, 1)), abs=1e-3)
    u, v = m.uvs[at].T
    assert np.corrcoef(u, m.positions[at, 2])[0, 1] > 0.99
    assert np.corrcoef(v, m.positions[at, 1])[0, 1] < -0.99


def test_marshals_stand_inside_their_hut_looking_at_the_track():
    ctx = oval()
    built = mp.build(mp.plan(venue(), ctx), ctx)
    crowd = [m for m in built.meshes if m.name.startswith((mp.PEOPLE_PREFIX, marshal_flags.IDLE))]
    assert len(crowd) == 1 + len(built.records) and all(m.renderable and m.visible for m in crowd)
    e, n, z = ctx.frame.from_ac(np.concatenate([m.positions for m in crowd]))
    inside = np.zeros(len(e), bool)
    for r in built.records:
        room = mp._footprint(ctx, r["e"], r["n"], r["d_m"]).buffer(-2 * mp.WALL_M)
        here = shapely.contains_xy(room, e, n)
        assert here.any() and 1.4 < np.ptp(z[here]) < mp.TOP_M
        assert z[here].min() == pytest.approx(r["h"], abs=0.02)  # feet on the floor
        inside |= here
    assert inside.all()
    # One looks up the track and one down it, both towards the road: a figure's shoes point the way it faces.
    (down,), swapped = mp._marshals((0.0, 0.0, 0.0), np.array([1.0, 0.0]), np.array([0.0, 1.0]), 0, 3, ctx.frame)
    for m, (x, y, way) in zip((swapped[0], down), mp.PEOPLE):
        e, n, z = ctx.frame.from_ac(m.positions)
        toe = np.array([e[z < 0.05].mean() - x, n[z < 0.05].mean() - y])
        assert toe[0] * way > 0.01 and toe[1] > 0.01


def test_the_flags_face_a_driver_coming_round_the_bend():
    ctx = oval()
    records = mp.plan(venue(), ctx)
    built = mp.build(records, ctx)
    for k, r in enumerate(built.records):
        m = next(m for m in built.meshes if m.name == marshal_flags.flag_name(k, "BLUE", 2))
        cloth = m.uvs[:, 0] < 0.75
        e, n, _ = ctx.frame.from_ac(m.positions[cloth])
        across = np.linalg.svd(np.column_stack([e - e.mean(), n - n.mean()]))[2][0]  # the cloth's line in plan
        for back in (100.0, 60.0, 40.0):
            p = ctx.at((r["d_m"] - back) % ctx.length)
            to = np.array([r["e"] - p["e"], r["n"] - p["n"]])
            seen = abs(across[0] * to[1] - across[1] * to[0]) / np.hypot(*to)  # 1 face on, 0 edge on
            assert seen > 0.85


def test_overalls_are_one_colour_that_no_flag_has():
    f = spectators.figure(np.random.default_rng(2), "folded", overalls=True)
    i, j = spectators._cells()["overalls"][0]
    uv = np.concatenate(f.uv) * spectators.CELLS_ACROSS
    wears = {tuple(c) for c in np.floor(uv).astype(int)}
    others = {c for k in ("top", "leg", "hat") for c in spectators._cells()[k]}
    assert (i, j) in wears and not wears & others


def test_no_posts_builds_nothing():
    assert mp.build([], oval()).meshes == []
