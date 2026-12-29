"""Guard rail, walls, tyres and debris fences on race tracks (`core.race.barriers`)."""

from pathlib import Path

import numpy as np
import pytest
import shapely

from mapcreator.core import race
from mapcreator.core.layout import RACE_CAR_BACK_M
from mapcreator.core.race import barriers
from mapcreator.core.scene import LocalFrame, Mesh
from mapcreator.pipeline import race_track
from mapcreator.providers import venues


def oval(straight=300.0, radius=50.0, half=5.0, ground=lambda e, n: 0.0 * e + 10.0, **more):
    """An oval driven anticlockwise from half way down its south straight, on level ground 10 m up."""
    lap = int(round(2 * (straight + np.pi * radius)))
    s = np.arange(lap + 1, dtype=float) * (2 * (straight + np.pi * radius) / lap)
    at = (s + straight / 2) % (straight + np.pi * radius)
    k = np.where(at >= straight, 1 / radius, 0.0)
    half_lap = (s + straight / 2) // (straight + np.pi * radius) % 2
    turn = np.clip(at - straight, 0, None) / radius
    heading = half_lap * np.pi + turn
    x = np.where(at < straight, at - straight / 2, straight / 2 + radius * np.sin(turn))
    y = np.where(at < straight, -radius, -radius * np.cos(turn))
    sign = np.where(half_lap == 0, 1, -1)
    xy = np.column_stack([x * sign, y * sign])
    xy[-1] = xy[0]
    n = len(s)
    wide = np.full(n, half)
    return race.Context(s, xy, np.full(n, 10.0), heading, k, wide, wide, np.zeros(n), np.zeros(n),
                        LocalFrame(0, 0, 0), ground, 0.0, shapely.LineString(xy).buffer(half),
                        corners=race.corners(s, k), **more)


def venue(barriers=(), **facts):
    return race.Venue(1, "Test", barriers=list(barriers), facts=facts)


def fact(id_, kind, xy, **more):
    return {"id": id_, "kind": kind, "xy": xy, "source": "test", "licence": "CC0", "estimated": False, **more}


DONE = {"barriers_complete": {"value": True}}


def lines(records):
    return shapely.union_all([shapely.LineString(r["line"]) for r in records])


def extent(mesh, frame):
    return shapely.MultiPoint(np.column_stack(frame.from_ac(mesh.positions)[:2])), mesh.positions[:, 1]


def test_an_unmapped_track_gets_rail_and_tyres_where_cars_hit_head_on():
    ctx = oval()
    recs = barriers.plan(venue(), ctx)
    assert recs and all(r["estimated"] and r["source"] == "rule" for r in recs)
    assert {r["kind"] for r in recs} == {"rail", "tyre"}
    assert lines(recs).distance(ctx.tarmac) >= barriers.RULE_CLEAR_M - 0.1
    # Nothing on the infield of a corner; tyres stand only outside the corners.
    bend = shapely.box(160, -60, 230, 60)
    assert lines(recs).intersection(bend).length > 0
    tyres = lines([r for r in recs if r["kind"] == "tyre"])
    assert tyres.distance(shapely.Point(0, -50)) > 100
    assert all(r["rows"] == barriers.TYRE_ROWS and r["backing"] == "rail" for r in recs if r["kind"] == "tyre")


def test_the_rule_stands_behind_a_trap():
    trap = shapely.box(210, -30, 250, 30)
    ctx = oval()
    ctx.patches.append(race.Patch("trap_0", trap, lambda e, n: 0 * e, "SAND", "gravel"))
    recs = barriers.plan(venue(), ctx)
    assert lines(recs).distance(trap) >= 1.0
    assert lines(recs).intersects(shapely.LineString([(200, 0), (260, 0)]))


def test_the_rule_comes_back_to_the_road_beside_a_deep_trap():
    trap = shapely.box(210, -12, 265, 12)  # 60 m deep, and on a small part of the bend only
    ctx = oval()
    ctx.patches.append(race.Patch("trap_0", trap, lambda e, n: 0 * e, "SAND", "gravel"))
    got = lines(barriers.plan(venue(), ctx))
    assert 1.0 <= got.distance(trap) < 6
    assert got.intersects(shapely.LineString([(260, 0), (280, 0)]))  # behind it
    for deg in (-35, 35):  # and round the rest of the bend as far out as without it
        u = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])
        out = shapely.LineString([(150, 0), np.array([150, 0]) + 130 * u]).intersection(got)
        assert 55 + 15 < shapely.distance(out, shapely.Point(150, 0)) < 55 + barriers.CORNER_M + 3


def test_the_rule_stands_at_the_top_of_a_bank():
    # Level for 8 m beyond the bend's tarmac, then a bank falling 4 m in 8.
    ctx = oval(ground=lambda e, n: 10.0 - 0.5 * np.clip(np.hypot(np.asarray(e) - 150, n) - 63, 0, 8) * (e > 150))
    recs = barriers.plan(venue(), ctx)
    bend = lines(recs).intersection(shapely.box(160, -100, 300, 100))
    r = np.hypot(*(shapely.get_coordinates(bend) - [150, 0]).T)
    assert bend.length > 100 and r.max() < 64
    assert lines(recs).distance(ctx.tarmac) >= barriers.RULE_CLEAR_M - 0.1


def test_the_rule_moves_up_to_the_brow_behind_a_trap():
    # The ground falls away right behind the trap, 0.4 m a metre.
    trap = shapely.box(210, -30, 240, 30)
    ctx = oval(ground=lambda e, n: 10.0 - 0.4 * np.clip(np.asarray(e) - 240, 0, 20))
    ctx.patches.append(race.Patch("trap_0", trap, lambda e, n: 0 * e, "SAND", "gravel"))
    r = next(r for r in barriers.plan(venue(), ctx) if shapely.LineString(r["line"]).crosses(
        shapely.LineString([(205, 0), (280, 0)])))
    gap = shapely.LineString(r["line"]).distance(trap)
    assert 1.0 <= gap - barriers.depth(r) / 2 + 0.1 and gap < 2.6


def test_a_collider_covers_the_barrier_on_a_slope():
    recs, got, ctx = planned(fact("a", "tyre", [(-50, -70), (50, -70)], rows=4, backing="rail"),
                             ctx=oval(ground=lambda e, n: 10.0 + 0.4 * np.asarray(n) + 0.0 * np.asarray(e)))
    drawn = np.concatenate([m.positions[:, 1] for m in got.meshes if m.renderable])
    wall = next(m for m in got.meshes if not m.renderable).positions[:, 1]
    assert wall.max() >= drawn.max() - 0.05 and wall.min() <= drawn.min() + 0.3


def test_the_rule_leaves_alone_a_side_with_its_own_barrier_and_a_surveyed_track():
    wall = {"id": 7, "tags": {"barrier": "wall"}, "xy": [[-140.0, -65.0], [140.0, -65.0]]}
    recs = barriers.plan(venue([wall]), oval())
    ruled = lines([r for r in recs if r["source"] == "rule"])
    assert ruled.intersection(shapely.box(-130, -90, 130, -50)).is_empty
    assert [r["id"] for r in barriers.plan(venue([wall], **DONE), oval())] == ["w7"]


def test_the_rule_sees_a_wall_mapped_over_the_tarmacs_edge():
    wall = {"id": 7, "tags": {"barrier": "wall"}, "xy": [[-140.0, -54.0], [140.0, -54.0]]}
    ruled = lines([r for r in barriers.plan(venue([wall]), oval()) if r["source"] == "rule"])
    assert ruled.intersection(shapely.box(-130, -90, 130, -50)).is_empty


def test_a_mapped_wall_of_unknown_make_is_an_estimate_until_the_facts_name_it():
    wall = {"id": 7, "tags": {"barrier": "wall"}, "xy": [[-100.0, -65.0], [100.0, -65.0]]}
    fence = {"id": 8, "tags": {"barrier": "fence"}, "xy": [[-100.0, -90.0], [100.0, -90.0]]}
    hedge = {"id": 9, "tags": {"barrier": "hedge"}, "xy": [[-100.0, -95.0], [100.0, -95.0]]}
    a, b = barriers.plan(venue([wall, fence, hedge], **DONE), oval())
    assert (a["kind"], a["estimated"], a["licence"]) == ("rail", True, "ODbL 1.0")
    assert (b["kind"], b["estimated"]) == ("fence", False)
    said = {"way": 7, "kind": "concrete", "source": "a report", "licence": None, "estimated": False}
    [c] = barriers.plan(venue([wall], barrier_kinds=[said], **DONE), oval())
    assert (c["kind"], c["estimated"]) == ("concrete", False) and "a report" in c["source"]


def test_a_barrier_stops_short_of_a_pit_box():
    wall = {"id": 7, "tags": {"barrier": "wall"}, "xy": [[-100.0, -65.0], [100.0, -65.0]]}
    ctx = oval()
    ctx.records["pit_lane"] = [{"item": "box", "e": 0.0, "n": -63.0}]
    left = lines(barriers.plan(venue([wall], **DONE), ctx))
    assert left.distance(shapely.Point(0.0, -63.0)) >= 3.0  # what validation asks
    assert left.length == pytest.approx(200.0, abs=8.0)


@pytest.mark.parametrize("way, start", [(-1, 100.0), (1, 20.0)])  # as raced, and reversed
def test_a_barrier_moves_out_round_the_cars_on_the_grid(way, start):
    wall = {"id": 7, "tags": {"barrier": "wall"}, "xy": [[-100.0, -56.5], [100.0, -56.5]]}
    ctx = oval()
    ctx.start_m = start
    ctx.records["markings"] = [{"kind": "start_line"}] + [
        {"kind": "car_box", "behind_line_m": 1.0 + 16 * k, "offset_m": -4.0} for k in range(4)]
    cars = shapely.MultiPoint([ctx.beside(start + way * (1.0 + 16 * k + RACE_CAR_BACK_M), -4.0) for k in range(4)])
    near = lines(barriers.plan(venue([wall], **DONE), oval())).distance(cars)
    left = lines(barriers.plan(venue([wall], **DONE), ctx))
    assert near < 3.0 <= left.distance(cars)
    assert left.geom_type == "LineString"  # moved out in one piece, not opened


def test_a_barrier_an_earlier_item_builds_is_left_to_it():
    wall = {"id": 7, "tags": {"barrier": "wall"}, "xy": [[-100.0, -65.0], [100.0, -65.0]]}
    ctx = oval()
    ctx.records["pit_lane"] = [{"id": "pit_wall", "barrier": 7}]
    assert barriers.plan(venue([wall], **DONE), ctx) == []


def test_a_barrier_opens_where_tarmac_passes_and_where_there_is_no_ground():
    ctx = oval(ground=lambda e, n: np.where(e > 90, np.nan, 10.0))
    ctx.tarmac = ctx.tarmac.union(shapely.box(-5, -80, 5, -50))
    recs, _, _ = planned(fact("a", "rail", [[-100, -65], [100, -65]]), ctx=ctx)
    assert [r["id"] for r in recs] == ["a", "a_1"]
    assert lines(recs).distance(shapely.box(-5, -80, 5, -50)) == pytest.approx(0.65, abs=0.11)
    assert 80 < lines(recs).bounds[2] <= 90


def test_a_barrier_keeps_off_the_pit_lanes_ground():
    ctx = oval(zones={"pit_lane": shapely.box(-20, -80, 20, -56)})
    recs, _, _ = planned(fact("a", "rail", [[-100, -65], [100, -65]]), ctx=ctx)
    assert len(recs) == 2 and lines(recs).distance(ctx.zones["pit_lane"]) > 0.5


def test_a_wall_mapped_a_little_over_the_tarmac_is_moved_off_it():
    ctx = oval()
    recs, _, _ = planned(fact("a", "concrete", [[-100, -54], [100, -54.5]]), ctx=ctx)  # the edge is at -55
    assert len(recs) == 1 and recs[0]["length_m"] == pytest.approx(200, abs=2)
    assert lines(recs).distance(ctx.tarmac) == pytest.approx(0.65, abs=0.11)


def test_a_wall_moved_off_a_bend_keeps_whole_normals():
    ctx = oval()
    a = np.linspace(-1.5, 1.5, 9)  # a few points round the outside of the east bend, a little over its edge
    line = np.column_stack([150 + 54 * np.cos(a), 54 * np.sin(a)]).tolist()
    recs, built, _ = planned(fact("a", "rail", line), ctx=ctx)
    assert len(recs) == 1
    for m in built.meshes:
        assert np.allclose(np.linalg.norm(m.normals, axis=1), 1, atol=1e-3), m.name


def planned(*facts_, ctx=None, **more):
    ctx = ctx or oval()
    recs = barriers.plan(race.Venue(1, None, facts={"barriers": list(facts_), **DONE, **more}), ctx)
    return recs, barriers.build(recs, ctx), ctx


@pytest.mark.parametrize("way", [1, -1])
def test_tyres_face_the_track_with_rail_behind_and_one_smooth_collider(way):
    line = [[-60, -65], [60, -65]][::way]
    recs, built, ctx = planned(fact("t", "tyre", line, rows=3, backing="rail"))
    solid = [m for m in built.meshes if not m.renderable]
    assert [m.name for m in solid] == ["1WALL_BARRIER_000"]
    deep = barriers.depth(recs[0])
    drawn = {}
    for m in built.meshes:
        m.validate()
        if m.renderable:
            drawn.setdefault(m.material, []).append(extent(m, ctx.frame)[0])
    tyres, rail = (shapely.union_all(drawn[k]) for k in (barriers.TYRE, barriers.RAIL))
    assert tyres.bounds[3] == pytest.approx(-65 + deep / 2, abs=0.05)  # the track is to the north
    assert rail.bounds[3] < tyres.bounds[1] + 0.05
    where, h = extent(solid[0], ctx.frame)
    assert where.bounds[3] == pytest.approx(-65 + deep / 2, abs=0.01)
    assert h.max() == pytest.approx(10 + barriers.TYRE_H, abs=0.01) and h.min() < 10
    # Every upright of the collider lies on the box round the barrier: nothing for a car to catch on.
    assert np.allclose(np.abs(np.array([p.y for p in where.geoms]) + 65), deep / 2, atol=0.01)


def test_a_debris_fence_raises_its_stretch_of_wall():
    recs, built, ctx = planned(fact("c", "concrete", [[-100, -65], [100, -65]]),
                               debris_fences=[{"xy": [[-20, -65], [30, -65]]}])
    tall = [r for r in recs if r["fence_m"]]
    assert len(recs) == 3 and [r["length_m"] for r in tall] == [50.0]
    mesh = [m for m in built.meshes if m.material == barriers.MESH]
    assert mesh and max(m.positions[:, 1].max() for m in mesh) == pytest.approx(13.5, abs=0.01)
    assert built.materials[barriers.MESH].kind == "alpha_test" and not mesh[0].cast_shadows
    tops = sorted(round(float(m.positions[:, 1].max()), 2) for m in built.meshes if not m.renderable)
    assert tops == [11.0, 11.0, 13.5]


@pytest.mark.parametrize("kind", barriers.KINDS)
def test_every_kind_is_wound_outwards_and_has_its_texture(kind):
    _, built, _ = planned(fact("x", kind, [[-60, -65], [0, -68], [60, -65]], rows=2))
    assert {m.material for m in built.meshes} <= set(built.materials) == set(built.textures)
    for m in built.meshes:
        m.validate()
        if m.renderable and m.material != barriers.MESH:
            p = m.positions[m.triangles]
            face = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
            assert np.allclose(np.linalg.norm(m.normals, axis=1), 1, atol=1e-3)
            assert ((face * m.normals[m.triangles].mean(axis=1)).sum(axis=1) > -1e-6).all(), m.name


def test_the_rail_shows_the_track_its_whole_face():
    _, built, _ = planned(fact("r", "rail", [[-60, -65], [60, -65]]))
    p = np.concatenate([m.positions[m.triangles] for m in built.meshes if m.renderable and len(m.positions) > 100])
    face = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]) / 2
    to_track = np.clip(-face[:, 2], 0, None).sum()  # the track is north, -z
    assert to_track > 0.95 * 120 * 3 * barriers.BEAM_H


def test_tyres_stay_cheap():
    _, built, _ = planned(fact("t", "tyre", [[-150, -65], [150, -65]], rows=4))
    tyres = sum(len(m.positions) for m in built.meshes if m.material == barriers.TYRE)
    assert tyres / 300 < 160  # vertices a metre, four rows deep


def test_a_traced_bend_is_smooth_and_a_sharp_corner_stays():
    bend = barriers._smooth([[0, 0], [25, 0], [48, 10]])
    turns = np.degrees(np.abs(np.diff(np.arctan2(*np.diff(bend, axis=0).T[::-1]))))
    assert turns.max() < 12 and shapely.LineString(bend).distance(shapely.Point(25, 0)) < 1e-9
    square = barriers._smooth([[0, 0], [20, 0], [20, 20]])
    assert shapely.LineString(square).length == pytest.approx(40)


WAYS = sorted(int(p.stem[1:]) for p in Path(venues.__file__).parent.glob("w[0-9]*.py"))
TRACED = [way for way in WAYS if any("line" in b for b in venues.load(way).get("barriers", []))]


@pytest.mark.parametrize("way", TRACED)
def test_a_traced_wall_is_built_where_its_points_say(way):
    """A long straight stretch beside a short one bows out, as far as onto the road, unless points hold it straight."""
    for f in venues.load(way)["barriers"]:
        if "line" not in f:
            continue
        lon, lat = np.asarray(f["line"], float).T
        xy = np.column_stack([(lon - lon[0]) * 111320 * np.cos(np.radians(lat[0])), (lat - lat[0]) * 110900])
        off = shapely.distance(shapely.LineString(xy), shapely.points(barriers._smooth(xy)))
        assert off.max() < 1.5, f["id"]


def test_a_rail_beside_the_pit_lane_faces_the_road():
    line = [(-50, -58), (50, -58)]  # 3 m from the road's edge, 1 m from the pit lane's
    ctx = oval()
    ctx.road = ctx.tarmac
    ctx.tarmac = shapely.union_all([ctx.road, shapely.box(-100, -70, 100, -59)])
    place = race.Venue(1, "Test", facts={"barriers": [fact("a", "rail", line)], **DONE})
    got = barriers.build(barriers.plan(place, ctx), ctx)
    rail = next(m for m in got.meshes if m.material == barriers.RAIL and m.renderable)
    y = np.column_stack(ctx.frame.from_ac(rail.positions)[:2])[:, 1]
    # The posts stand behind the beams, which bulge towards the track: more of the rail's points are on its side.
    assert np.median(y) > -58


def test_a_painted_rail_stands_close_round_a_corner_and_the_rule_goes_on_behind_the_trap():
    ctx = oval()
    ctx.patches.append(race.Patch("trap_0", shapely.box(206, -45, 250, -10), lambda e, n: 0 * e, "SAND", "gravel"))
    near = {"id": "exit", "xy": [200, 0], "before_m": 0.0, "after_m": 60.0, "from_edge_m": 1.5, "kind": "rail",
            "paint": "white", "source": "test", "licence": "CC0", "estimated": True}
    place = race.Venue(1, "Test", facts={"roadside_barriers": [near]})
    recs = barriers.plan(place, ctx)
    rail = next(r for r in recs if r["id"] == "exit")
    line = shapely.LineString(rail["line"])
    assert line.distance(ctx.tarmac) == pytest.approx(1.5 + barriers.RAIL_D / 2, abs=0.1)
    assert line.length == pytest.approx(60 * (50 + 5 + 1.65) / 50, rel=0.05)
    # Nothing behind the rail but where the rule laps its end, and still something behind the trap.
    rule = lines([r for r in recs if r["source"] == "rule"])
    assert not rule.intersects(shapely.LineString([(190, 30), (230, 90)]))
    assert rule.intersects(shapely.LineString([(230, -28), (290, -28)]))
    assert rule.intersects(shapely.LineString([(206, 2), (290, 5)]))
    got = barriers.build(recs, ctx)
    assert {m.material for m in got.meshes if m.renderable and "_RAIL_WHITE" in m.name} == {barriers.WHITE}
    assert barriers.WHITE in got.materials and barriers.WHITE in got.textures


def test_nothing_to_build():
    built = barriers.build([], oval())
    assert built.meshes == [] and built.materials == {} and built.textures == {} and built.zones is None


@pytest.mark.parametrize("way", [139014945, 141008363])
def test_the_venues_facts_are_whole(way):
    doc = venues.load(way)
    for f in doc.get("barriers", []) + doc.get("barrier_kinds", []):
        assert f["kind"] in barriers.KINDS
    for f in doc.get("barriers", []) + doc.get("barrier_kinds", []) + doc.get("debris_fences", []):
        assert f["source"] and "licence" in f and isinstance(f["estimated"], bool)
        for lon, lat in f.get("line", []):
            assert 147.2 < lon < 147.4 and -42.8 < lat < -41.6
    ids = [f["id"] for f in doc.get("barriers", [])]
    assert len(ids) == len(set(ids))


def test_the_rule_s_rail_curls_away_at_an_open_end_or_goes_to_the_mapped_one_beside_it():
    ctx = oval()
    line = np.array([[-100.0, -63.0], [100.0, -63.0]])
    none = shapely.Polygon()
    out = barriers._finished(line, [], [], none, ctx)
    deep = barriers.CURL_R_M * (1 - np.cos(np.radians(barriers.CURL_DEG)))
    assert np.allclose(out[[0, -1], 1], -63.0 - deep) and np.abs(out[:, 0]).max() < 100.0
    last = out[-1] - out[-2]
    assert np.degrees(np.arctan2(-last[1], last[0])) > 60.0  # its end faces away from the track, not along it
    on = barriers._finished(line, [np.array([[101.0, -63.0], [140.0, -63.0]])], [], none, ctx)
    assert np.allclose(on[-1], line[-1]) and on[0, 1] < -65.0
    assert np.allclose(barriers._finished(line, [], [], shapely.box(80.0, -70.0, 105.0, -63.5), ctx)[-1], line[-1])
    joined = barriers._finished(line, [], [np.array([[101.0, -67.0], [140.0, -67.0]])], none, ctx)
    assert np.allclose(joined[-1], [101.0, -67.0])


def test_a_mapped_barrier_s_material_says_what_it_is():
    def kind(tag, material):
        w = {"id": 7, "tags": {"barrier": tag, "material": material}, "xy": [[-100.0, -65.0], [100.0, -65.0]]}
        return [(r["kind"], r["estimated"]) for r in barriers.plan(venue([w], **DONE), oval())]

    assert kind("guard_rail", "concrete") == [("concrete", False)] and kind("wall", "metal") == [("rail", False)]
    assert kind("retaining_wall", "tyres") == [("tyre", False)] and kind("fence", "tires") == [("tyre", False)]
    assert kind("fence", "metal") == [("fence", False)] and kind("retaining_wall", "concrete") == []
    assert kind("wall", "stone") == [("rail", True)]


@pytest.mark.parametrize("y", [-56.5, -55.2])  # clear of the road, and mapped too near its edge
def test_a_mapped_rail_s_end_close_to_the_road_curls_away_from_it(y):
    rail = {"id": 7, "tags": {"barrier": "guard_rail"}, "xy": [[-60.0, y], [60.0, y]]}
    ctx = oval()
    [r] = barriers.plan(venue([rail], **DONE), ctx)
    line = np.array(r["line"])
    assert line[:, 0].min() < -60.0 and line[:, 0].max() > 60.0 and (line[[0, -1], 1] < y - 2.0).all()
    assert shapely.LineString(line).distance(ctx.tarmac) >= 0.5
    far = {**rail, "xy": [[-60.0, -65.0], [60.0, -65.0]]}
    assert np.array(barriers.plan(venue([far], **DONE), ctx)[0]["line"])[:, 0].max() == pytest.approx(60.0)
    on = {**rail, "id": 8, "xy": [[62.0, y], [80.0, y - 1.0]]}
    first = next(r for r in barriers.plan(venue([rail, on], **DONE), ctx) if r["id"] == "w7")
    assert np.array(first["line"])[:, 0].max() == pytest.approx(60.0, abs=0.1)


def test_tyres_stand_before_a_mapped_wall_only_where_cars_meet_it_head_on():
    ctx = oval()
    across = {"id": 5, "tags": {"barrier": "wall"}, "xy": [(240, -80), (240, 80)]}  # past the end of the straight
    beside = {"id": 6, "tags": {"barrier": "wall"}, "xy": [(-100, -62), (100, -62)]}
    recs = barriers.plan(venue([across, beside]), ctx)
    tyres = [r for r in recs if r["kind"] == "tyre" and "tyres by rule" in r["source"]]
    assert tyres and all(r["id"].startswith("w5") and r["estimated"] and r["rows"] == barriers.TYRE_ROWS for r in tyres)
    backs = [np.array(r["line"])[:, 0].mean() + barriers.depth(r) / 2 for r in tyres]
    assert backs == pytest.approx([240 + barriers.RAIL_D / 2] * len(backs), abs=0.05)  # the wall stays where it is
    rail = lines([r for r in recs if r["id"].startswith("w5") and r["kind"] == "rail"])
    assert lines(tyres).length + rail.length == pytest.approx(160, abs=15)  # its open ends curl away
    # Not where the facts say what the wall is, nor at a track whose tyre walls are mapped.
    said = {"barrier_kinds": [{"way": 5, "kind": "rail", "source": "test"}]}
    mapped = {"id": 7, "tags": {"barrier": "wall", "material": "tyres"}, "xy": [(-240, -20), (-240, 20)]}
    for place in (venue([across], **said), venue([across, mapped])):
        assert not any("tyres by rule" in r["source"] for r in barriers.plan(place, ctx))


@pytest.mark.parametrize("gap, rows", [(1.0, None), (1.7, 1), (2.2, 2), (4.0, 3)])
def test_tyres_before_a_close_wall_are_as_deep_as_there_is_room_for(gap, rows):
    ctx = oval()
    wall = barriers._record("w5", "rail", [(-50, -55 - gap), (50, -55 - gap)], source="OpenStreetMap",
                            licence="ODbL 1.0", estimated=True)
    got = barriers._in_front(wall, wall["xy"], ctx.tarmac, ctx, {})
    assert (got and got["rows"]) == rows


def test_a_street_circuit_is_walled_on_both_sides():
    street = {"street_walls": {"straight_m": 2.5, "corner_m": 6.0, "source": "x", "licence": None, "estimated": True}}
    ctx = oval()
    found = barriers.plan(venue(**street), ctx)
    walls = [r for r in found if r["kind"] == "concrete"]
    assert walls and {r["kind"] for r in found} <= {"concrete", "tyre"}
    assert all(r["fence_m"] > 0 and r["backing"] in (None, "concrete") for r in found)
    gap = [shapely.LineString(r["line"]).distance(ctx.tarmac) for r in walls]
    assert min(gap) >= 1.0 and max(gap) < 6.5
    total = sum(r["length_m"] for r in found)
    assert total > 1.8 * ctx.length


def test_a_street_circuit_can_be_railed_instead_of_walled():
    street = {"street_walls": {"kind": "rail", "straight_m": 1.0, "corner_m": 1.5, "source": "x", "licence": None,
                               "estimated": True}}
    ctx = oval()
    found = barriers.plan(venue(**street), ctx)
    rails = [r for r in found if r["kind"] == "rail"]
    assert rails and {r["kind"] for r in found} <= {"rail", "tyre"}
    assert all(r["fence_m"] > 0 and r["backing"] in (None, "rail") for r in found)
    assert max(shapely.LineString(r["line"]).distance(ctx.tarmac) for r in rails) < 2.0
    assert sum(r["length_m"] for r in found) > 1.8 * ctx.length


def test_no_tree_stands_between_the_track_and_a_barrier():
    tarmac = shapely.LineString([(0, 0), (200, 0)]).buffer(5.0, cap_style="flat")
    rail = shapely.LineString([(0, 25), (100, 25)])
    trees = np.array([
        [50.0, 15.0],  # in front of the rail
        [50.0, 30.0],  # behind it
        [150.0, 12.0],  # no barrier about, and near the road
        [150.0, 18.0],  # no barrier about, and further off
        [50.0, -12.0],  # the other side, near the road
        [50.0, 120.0],
    ])
    assert barriers.in_the_run_off(trees, tarmac, rail).tolist() == [True, False, True, False, True, False]
    assert not barriers.in_the_run_off(trees[:0], tarmac, rail).any()
    # With no barriers at all, only what's near the road goes.
    assert barriers.in_the_run_off(trees, tarmac, shapely.GeometryCollection()).sum() == 2


def test_a_link_road_has_tyres_where_its_cars_meet_a_rail():
    line = np.array([(40.0, 30.0), (40.0, -30.0)])
    ctx = oval()
    road = np.column_stack([np.arange(-40.0, 1.0), np.zeros(41)])  # across the infield, straight at it
    half = np.full(41, 4.0)
    assert not any(tyres for _, tyres in barriers._tyre_runs(ctx, [line])[0])
    assert any(tyres for _, tyres in barriers._tyre_runs(ctx, [line], [(road, np.zeros(41), half, half)])[0])


STREET = {"straight_m": 2.5, "corner_m": 6.0}


def walled(ctx, v, sides=(1.0, -1.0)):
    """The share of the lap with a concrete wall or tyres within 12 m of the road's middle, on each side."""
    walls = shapely.union_all([shapely.LineString(b["line"]) for b in barriers.plan(v, ctx)
                               if b["kind"] in ("concrete", "tyre")])
    left = np.column_stack([-np.sin(ctx.heading), np.cos(ctx.heading)])
    return [shapely.intersects(shapely.linestrings(np.stack([ctx.xy, ctx.xy + side * 12.0 * left], axis=1)), walls).mean()
            for side in sides]


def test_a_street_circuit_has_walls_where_its_two_sides_run_close_together():
    ctx = oval(radius=16.0)  # 22 m of infield, and a wall for each straight in it
    assert min(walled(ctx, venue(street_walls=STREET))) > 0.95


def test_a_street_circuit_has_walls_past_a_park_s_fence_and_a_car_park():
    ctx = oval()
    y = -50.0 - 5.0 - 3.0
    park = {"id": 7, "tags": {"barrier": "fence"}, "xy": np.array([(-100.0, y), (0.0, y), (0.0, y - 40.0)])}
    ctx.patches = [race.Patch("access_w1", shapely.box(20, y - 40, 80, y), ctx.ground, "PADDOCK", "paddock_seal")]
    v = venue([park], street_walls=STREET)
    assert min(walled(ctx, v)) > 0.95
    # The fence makes way for the wall, and stands where it leaves it.
    fence = [shapely.LineString(b["line"]) for b in barriers.plan(v, ctx) if b["kind"] == "fence"]
    assert fence and max(shapely.get_coordinates(g)[:, 1].max() for g in fence) < y - 1.0


def test_no_wall_stands_on_a_road_that_goes_under_the_track():
    under = shapely.box(-4, -80, 4, -20)  # an 8 m road below the middle of the south straight
    before, after = (lines(barriers.plan(venue(street_walls=STREET), c)) for c in (oval(), oval(crossing=under)))
    assert before.intersects(under) and after.distance(under) > barriers.TARMAC_GAP_M
    assert before.length - after.length < 4 * 12


def test_no_fence_stands_on_the_kerb_of_the_track_s_own_bridge():
    # A bridge's railing, mapped on the kerb between the road's edge and the parapet, 8 m either side of the bridge's end.
    y = -50.0 - 5.0 - 0.55
    railing = {"id": 7, "tags": {"barrier": "fence"}, "xy": np.array([(-8.0, y), (8.0, y)])}
    corners = np.array([(0.0, -56.0), (15.0, -56.0), (15.0, -55.0), (0.0, -55.0)])
    top = oval().frame.to_ac(*corners.T, np.full(4, 10.0)).astype(np.float32)
    kerb = Mesh("1ROAD_BK0R", "kerb", top, np.tile(np.float32([0, 1, 0]), (4, 1)), np.zeros((4, 2), np.float32),
                np.array([[0, 1, 2], [0, 2, 3]]))
    outline = race_track._crossing([kerb], oval().frame)
    assert outline.equals(shapely.box(0, -56, 15, -55))
    v = venue([railing])
    before, after = ([b for b in barriers.plan(v, c) if b["kind"] == "fence"] for c in (oval(), oval(crossing=outline)))
    assert lines(before).intersects(outline)
    assert lines(after).distance(outline) > barriers.TARMAC_GAP_M and lines(after).length > 6.0
