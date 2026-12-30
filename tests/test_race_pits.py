"""A race track's pit lane and pit buildings (`core.race.pit_lane`, `core.race.pit_buildings`)."""

from dataclasses import replace

import numpy as np
import pytest
import shapely
import shapely.affinity

from mapcreator.core import ai_line, race
from mapcreator.core.layout import Layout, RoadModel
from mapcreator.core.package import SURFACE_KEYS
from mapcreator.core.race import Patch, pit_buildings, pit_lane
from mapcreator.core.scene import LocalFrame

STRAIGHT, RADIUS, HALF = 400.0, 60.0, 5.0
FORWARD, REVERSE = Layout("forward", False, "forward"), Layout("reverse", True, "reverse")


def track(slope=0.0, radius=RADIUS, straight=STRAIGHT, east=0.0):
    """An oval driven anticlockwise, its start 100 m along the south straight (y = 0, driven east), rising north."""
    lap = 2 * straight + 2 * np.pi * radius
    s = np.linspace(0.0, lap, int(lap) + 1)
    d = (s + 100.0) % lap
    arc = np.pi * radius
    x, y, hd = np.zeros_like(d), np.zeros_like(d), np.zeros_like(d)
    a = d < straight
    x[a] = d[a]
    b = (d >= straight) & (d < straight + arc)
    t = (d[b] - straight) / radius
    x[b], y[b], hd[b] = straight + radius * np.sin(t), radius - radius * np.cos(t), t
    c = (d >= straight + arc) & (d < 2 * straight + arc)
    x[c], y[c], hd[c] = straight - (d[c] - straight - arc), 2 * radius, np.pi
    e = d >= 2 * straight + arc
    t = (d[e] - 2 * straight - arc) / radius
    x[e], y[e], hd[e] = -radius * np.sin(t), radius + radius * np.cos(t), np.pi + t
    xy = np.column_stack([x + east, y])
    xy[-1] = xy[0]
    hd = np.unwrap(hd)
    k = np.where(b | e, 1 / radius, 0.0)
    z, half, fall = slope * y, np.full(len(s), HALF), np.full(len(s), 0.02)
    frame = LocalFrame(0.0, 0.0, 0.0)
    ctx = race.Context(s, xy, z, hd, k, half, half, fall, fall, frame, lambda e, n: slope * np.asarray(n, float), 0.0,
                       shapely.LineString(xy).buffer(HALF))
    road = RoadModel.from_arrays(s, xy, z, hd, k, np.gradient(z, s), half, half, fall, fall, False)
    ctx.line = ai_line.build(road, frame, start=0.0)
    return ctx


def way(id, xy, role="pit_lane", **tags):
    return {"id": id, "role": role, "tags": tags, "xy": [list(map(float, p)) for p in xy]}


# South of the straight, so on the right of an anticlockwise track.
LANE = way(1, [(40, 0), (80, -20), (320, -20), (360, 0)], highway="raceway", name="Pit lane")
APRON = way(2, [(100, -24), (300, -24), (300, -32), (100, -32), (100, -24)], "pit_lane", area="yes", name="Pit lane")
GARAGES = way(3, [(100, -32), (300, -32), (300, -42), (100, -42), (100, -32)], None, building="yes",
              name="Pit Garages", **{"building:levels": "1"})
UPPER = way(4, [(200, -32), (260, -32), (260, -42), (200, -42), (200, -32)], None,
            **{"building:part": "yes", "building:levels": "2"})


def venue(ways=(LANE,), areas=(), buildings=(), facts=None):
    return race.Venue(9, "Made up", [*ways, *areas], buildings=list(buildings), facts=facts or {})


def of(records, item):
    return [r for r in records if r["item"] == item]


ENTRY = way(11, [(40, 0), (80, -20)], highway="raceway", name="Pit entry", oneway="yes")
MIDDLE = way(9, [(80, -20), (320, -20)], highway="raceway", name="Pit lane", oneway="yes")
EXIT = way(10, [(320, -20), (360, 0)], highway="raceway", name="Pit exit", oneway="yes")


def ends(line):
    return [tuple(np.round(p, 1).tolist()) for p in line[[0, -1]]]


def test_a_pit_lane_in_pieces_is_joined_whatever_order_they_come_in():
    ctx = track()
    for ways in ([ENTRY, MIDDLE, EXIT], [MIDDLE, EXIT, ENTRY], [EXIT, ENTRY, MIDDLE]):
        assert ends(pit_lane.through(ways, ctx.xy)) == [(40.0, 0.0), (360.0, 0.0)]


def test_the_cars_exit_is_taken_before_a_longer_one_for_motorcycles_and_the_old_lane_never():
    ctx = track()
    bikes = way(12, [(320, -20), (340, -20), (395, 0)], highway="raceway", name="Pit exit - Motorcycles")
    assert ends(pit_lane.through([ENTRY, MIDDLE, bikes, EXIT], ctx.xy))[1] == (360.0, 0.0)
    assert ends(pit_lane.through([ENTRY, MIDDLE, bikes], ctx.xy))[1] == (395.0, 0.0)
    old = way(13, [(10, 0), (40, -40), (360, -40), (390, 0)], highway="raceway", name="Old Pit Lane")
    assert pit_lane._ways(venue(ways=[LANE, old])) == [LANE]


def test_of_two_pit_lanes_the_one_beside_the_start_line_is_built():
    ctx = track()
    north = way(14, [(380, 120), (350, 140), (30, 140), (10, 120)], highway="raceway", name="Pit lane")
    assert ends(pit_lane.through([LANE, north], ctx.xy))[0] == (380.0, 120.0)  # the longer, when that isn't known
    at, _ = ctx.station(200.0, 0.0)
    assert ends(pit_lane.through([LANE, north], ctx.xy, at))[0] == (40.0, 0.0)


def test_the_pit_lane_of_the_circuit_next_door_isnt_this_ones():
    """The kart tracks at Teretonga Park and Hampton Downs were given the car circuit's, and Victor Harbor a street of today's
    that's called Pit Lane, 90 m off its lap: none of them passed its checks."""
    ctx = track()
    beside = way(15, [(40, -90), (80, -110), (320, -110), (360, -90)], highway="raceway", name="Pit lane", oneway="yes")
    assert pit_lane.through([beside], ctx.xy) is None
    assert pit_lane.lane(venue(ways=[beside]), ctx) is None
    assert ends(pit_lane.through([LANE, beside], ctx.xy)) == [(40.0, 0.0), (360.0, 0.0)]


def test_a_lane_that_begins_on_another_circuit_starts_where_it_meets_this_one():
    xy = [(20, 15), (40, 0), (80, -20), (320, -20), (360, 0)]
    got = pit_lane.through([way(1, xy, highway="raceway", oneway="yes")], track().xy, start_m=0.0)
    assert np.allclose(got, xy[1:])


def test_a_wall_mapped_between_the_lane_and_the_track_is_the_pit_wall():
    ctx = track()
    wall = {"id": 21, "tags": {"barrier": "wall"}, "xy": [[100.0, -13.0], [300.0, -13.0]]}
    behind = {"id": 22, "tags": {"barrier": "wall"}, "xy": [[100.0, -26.0], [300.0, -26.0]]}
    place = race.Venue(9, "Made up", [LANE], barriers=[behind, wall])
    [record] = of(pit_lane.plan(place, ctx), "wall")
    assert record["barrier"] == "21"  # so `barriers` leaves that one alone
    assert shapely.LineString(record["xy"]).length == pytest.approx(200.0, abs=5.0)
    drive = shapely.LineString(pit_lane.lane(place, ctx).drive.xy)
    assert drive.distance(shapely.Point(200.0, -13.0)) == pytest.approx(pit_lane.WALL_GAP_M + pit_lane.FAST_M / 2, abs=0.1)
    assert of(pit_lane.plan(race.Venue(9, "Made up", [LANE], barriers=[behind]), ctx), "wall") == []


def test_no_pit_lane_mapped_builds_nothing():
    ctx = track()
    halves = [way(1, [(40, 0), (80, -20), (150, -20)]), way(5, [(200, -20), (320, -20), (360, 0)])]
    for v in (venue(ways=()), venue(ways=halves)):  # none, and one in two pieces
        assert pit_lane.patches(v, ctx) == [] and pit_lane.plan(v, ctx) == []
    assert pit_lane.build([], ctx).meshes == []
    assert pit_buildings.plan(venue(buildings=[GARAGES]), ctx) == []


def test_the_limiter_is_on_between_the_limit_lines_only():
    ctx = track()
    v = venue(areas=[APRON])
    found = pit_lane.patches(v, ctx)
    keys = {p.id: p.key for p in found}
    assert keys["pit_entry"] == keys["pit_exit"] == "ROAD"
    assert keys["pit_lane"] == keys["pit_apron"] == "PITLANE"
    a, b = pit_lane.plan(v, ctx)[0]["limits_m"]
    drive = pit_lane.Line(LANE["xy"])
    limited = shapely.unary_union([p.outline for p in found if p.key == "PITLANE"])
    assert all(limited.contains(shapely.Point(drive.at([t])[0])) for t in (a + 1, b - 1))
    assert not limited.contains(shapely.Point(drive.at([a - 1])[0]))
    # None of it is on the track, no two pieces overlap, and there's no gap between them.
    whole = shapely.unary_union([p.outline for p in found])
    assert whole.intersection(ctx.tarmac).area < 0.01
    assert sum(p.outline.area for p in found) == pytest.approx(whole.area, abs=0.1)
    assert whole.geom_type == "Polygon"


def test_boxes_are_in_the_working_lane_nose_first_and_clear_of_each_other():
    ctx = track()
    records = pit_lane.plan(venue(areas=[APRON], buildings=[GARAGES]), ctx)
    boxes = of(records, "box")
    assert 2 <= len(boxes) <= pit_lane.BOX_MAX
    x, y = np.array([(b["e"], b["n"]) for b in boxes]).T
    assert (y < -20 - pit_lane.FAST_M / 2 - pit_lane.CAR_HALF_M + 1e-6).all() and (y > -31).all()
    assert (np.diff(x) <= -pit_lane.BOX_APART_M).all()  # the first is nearest the exit
    assert np.allclose([b["heading"] for b in boxes], 0.0, atol=0.01)
    assert records[0]["side"] == "R" and "working_lane" not in records[0]["estimated"]


def test_the_first_box_has_room_to_pull_out_and_the_limit_lines_cross_all_the_ground():
    apron = way(2, [(60, -8), (300, -8), (300, -32), (60, -32), (60, -8)], "pit_lane", area="yes", name="Pit lane")
    records = pit_lane.plan(venue(areas=[apron]), track())
    (head,) = of(records, "lane")
    assert head["work_m"][1] - max(b["at_m"] for b in of(records, "box")) >= pit_lane.BOX_AHEAD_M - 0.1
    ground = shapely.Polygon(head["outline"])
    for r in records:
        if r["item"] == "line" and r["kind"].startswith("limit"):
            line = shapely.LineString(r["xy"])
            a, b = np.array(r["xy"])
            past = shapely.LineString([a - (b - a) * 3, b + (b - a) * 3]).intersection(ground)
            here = next(g for g in shapely.get_parts(past) if g.intersects(line))
            assert line.length == pytest.approx(here.length, abs=0.3)


def test_a_long_apron_takes_a_full_field():
    ctx = track()
    assert len(of(pit_lane.plan(venue(areas=[APRON]), ctx), "box")) == pit_lane.BOX_MAX


def test_a_short_lane_takes_a_second_row_beside_the_gaps_in_the_first():
    apron = way(2, [(120, -21), (230, -21), (230, -28), (120, -28), (120, -21)], "pit_lane", area="yes", name="Pit lane")
    records = pit_lane.plan(venue(areas=[apron]), track())
    (head,) = of(records, "lane")
    found = of(records, "box")
    assert len(found) > (head["work_m"][1] - head["work_m"][0]) / pit_lane.BOX_APART_M + 1  # more than one row holds
    ground = shapely.Polygon(head["outline"])
    fast = shapely.LineString(head["xy"]).buffer(pit_lane.FAST_M / 2 - 0.02)
    cars = [shapely.affinity.rotate(shapely.box(b["e"] - 2.3, b["n"] - 0.95, b["e"] + 2.3, b["n"] + 0.95), b["heading"],
                                    use_radians=True) for b in found]
    for i, car in enumerate(cars):
        assert ground.buffer(0.02).contains(car) and not fast.intersects(car)
        assert all(car.distance(c) > 0.2 for c in cars[:i])


def test_with_nothing_but_the_way_the_width_is_an_estimate():
    ctx = track()
    records = pit_lane.plan(venue(), ctx)
    assert "working_lane" in records[0]["estimated"] and len(of(records, "box")) >= 2


def test_a_way_drawn_backwards_is_driven_the_right_way():
    ctx = track()
    lane = pit_lane.plan(venue(ways=[LANE | {"xy": LANE["xy"][::-1]}]), ctx)[0]
    assert lane["xy"][0] == [40.0, 0.0] and lane["side"] == "R"


def test_a_lane_nearer_to_the_other_side_of_the_lap_still_runs_as_its_own_does():
    """Monaco's pits: between the start straight and the harbour's edge, and nearer to that."""
    inside = way(1, [(40, 0), (70, 75), (330, 75), (360, 0)], highway="raceway")  # the lap comes back at 120
    xy = pit_lane.lane(venue([inside]), track()).drive.xy
    assert xy[0, 0] == pytest.approx(40, abs=1) and xy[-1, 0] == pytest.approx(360, abs=1)


def test_of_two_ways_in_the_one_that_belongs_to_this_part_of_the_lap_is_taken():
    """The Nürburgring's 24 hours lap: the Grand Prix lane begins before the lap leaves for the Nordschleife."""
    early = way(1, [(395, 120), (330, 60), (120, -14), (320, -14), (360, 0)], highway="raceway", oneway="yes")
    late = way(2, [(40, 0), (120, -14)], highway="raceway", oneway="yes")
    xy = pit_lane.through([early, late], track().xy, 0.0)
    assert np.hypot(*(xy[0] - (40, 0))) < 1 and np.hypot(*(xy[-1] - (360, 0))) < 1


def test_a_working_lane_short_of_room_reaches_further_along():
    """The Nürburgring's 24 hours lap: past its first 55 m the usual stretch lies beside the pit building."""
    building = way(9, [(170, -24), (420, -24), (420, -40), (170, -40), (170, -24)], None, building="yes")
    short = pit_lane.plan(venue(ways=[LANE], buildings=[building]), track())
    whole = pit_lane.plan(venue(ways=[LANE]), track())
    assert short[0]["work_m"][0] < 60 and whole[0]["work_m"][0] > 90
    assert 13 < len(of(short, "box")) < len(of(whole, "box")) == pit_lane.BOX_MAX


def test_the_drive_line_keeps_by_a_mapped_wall():
    ctx = track()
    facts = {"pit_lane": {"ways": [1]}, "pit_wall": {"xy": [[100, -14], [300, -14]]},
             "pit_lane_outer_edge": {"xy": [[300, -25], [100, -25]]}}  # drawn the other way round
    v = venue(ways=[LANE | {"role": "service"}], facts=facts)
    records = pit_lane.plan(v, ctx)
    drive = np.array(records[0]["xy"])
    middle = drive[(drive[:, 0] > 150) & (drive[:, 0] < 250)]
    assert np.allclose(middle[:, 1], -14 - pit_lane.WALL_GAP_M - pit_lane.FAST_M / 2, atol=0.05)
    assert all(-25 < b["n"] < middle[0, 1] for b in of(records, "box"))
    built = pit_lane.build(records, ctx)
    assert {"PIT_WALL", "1WALL_PITWALL", "PIT_BOARDS"} == {m.name for m in built.meshes}
    for m in built.meshes:
        m.validate()
        assert m.material in built.materials and built.materials[m.material].texture in built.textures
    assert not next(m for m in built.meshes if m.name == "1WALL_PITWALL").renderable
    assert not any(key in m.name for m in built.meshes for key in SURFACE_KEYS)  # a wall is a wall and nothing else


def test_a_wall_as_long_as_the_lane_leaves_the_way_in_and_out_open():
    """Sebring's, whose lane is mapped from beside the track to beside it, not from the track."""
    lane = way(1, [(80, -14), (320, -14)], highway="raceway", name="Pit lane")
    facts = {"pit_lane": {"ways": [1]}, "pit_wall": {"xy": [[80, -9], [320, -9]]}}
    records = pit_lane.plan(venue(ways=[lane], facts=facts), track())
    (wall,) = of(records, "wall")
    e = np.array(wall["xy"])[:, 0]
    assert e.min() == pytest.approx(80 + pit_lane.WALL_END_M, abs=1.5)
    assert e.max() == pytest.approx(320 - pit_lane.WALL_END_M, abs=1.5)


def test_heights_meet_the_track_and_follow_the_ground():
    ctx = track(slope=0.05)
    height = pit_lane.patches(venue(areas=[APRON]), ctx)[0].height
    at_edge = height(np.array([200.0]), np.array([-HALF]))
    assert at_edge[0] == pytest.approx(-0.02 * HALF, abs=0.01)
    out = height(np.array([200.0, 200.0]), np.array([-20.0, -30.0]))
    assert np.allclose(out, -1.0, atol=0.05)  # level across the lane, at the ground's height on its line


def test_a_tunnel_under_the_lane_leaves_no_dip_in_it():
    t = np.arange(0.0, 400.0)
    slope = 10.0 - 0.03 * t  # as Hampton Downs' lane falls
    notch = slope - 3.4 * np.clip((6.0 - np.abs(t - 200.0)) / 3.0, 0.0, 1.0)
    assert np.allclose(pit_lane._over_notches(t, notch), slope, atol=0.03)
    # A hollow or a crest of its own is the lane's, and stays.
    for own in (slope - 1.0 * np.exp(-((t - 200.0) / 40.0) ** 2), slope + 1.0 * np.exp(-((t - 200.0) / 15.0) ** 2)):
        assert np.array_equal(pit_lane._over_notches(t, own), own)


def test_the_lane_meets_a_road_that_crosses_it_with_no_step(monkeypatch):
    ctx = track()
    over = Patch("link_x", shapely.box(196.0, -60.0, 204.0, 0.0), lambda e, n: np.full(np.shape(e), -0.6), "LINK", "seal")
    monkeypatch.setattr(pit_lane.layouts, "patches", lambda venue, ctx: [over])
    e = np.arange(150.0, 250.0)

    def heights(v):
        return next(p for p in pit_lane.patches(v, ctx) if p.id == "pit_lane").height(e, np.full(len(e), -20.0))

    assert np.allclose(heights(venue()), 0.0, atol=0.01)  # nothing crosses it
    h = heights(venue([LANE, way(5, [(200, -60), (200, 0)], "link", highway="raceway")]))
    assert np.allclose(h[(e >= 196) & (e <= 204)], -0.6) and np.allclose(h[(e < 175) | (e > 225)], 0.0, atol=0.01)
    assert np.abs(np.diff(h)).max() < 0.05


def test_the_ai_line_leaves_and_rejoins_the_racing_line(tmp_path):
    ctx = track()
    v = venue(areas=[APRON])
    ctx.records["pit_lane"] = pit_lane.plan(v, ctx)
    built = pit_lane.layout(ctx, FORWARD)
    line = built.ai_lines["pit_lane.ai"]
    racing = shapely.LineString(np.vstack([ctx.line.pos, ctx.line.pos[:1]])[:, [0, 2]])
    off = shapely.distance(racing, shapely.points(line.pos[:, [0, 2]]))
    assert off[0] < 0.1 and off[-1] < 0.1 and off.max() > 10
    e, n = line.pos[:, 0], -line.pos[:, 2]
    middle = (e > 120) & (e < 280) & (n < 10)
    assert np.allclose(n[middle], -20.0, atol=0.1)
    assert np.allclose(line.extra[middle, 0] * 3.6, pit_lane.LIMIT_KMH, atol=0.5)
    step = np.hypot(*np.diff(line.pos[:, [0, 2]], axis=0).T)
    assert step.min() > 4 and step.max() < 6
    assert np.allclose(np.linalg.norm(line.extra[:, 13:16], axis=1), 1.0)
    assert (line.extra[:-1, 13] * np.diff(e) - line.extra[:-1, 15] * np.diff(n) > 0).all()  # it points along itself
    assert (line.extra[:, 10] > 0.9).all()
    ai_line.write(tmp_path / "pit_lane.ai", line)
    assert np.allclose(ai_line.read(tmp_path / "pit_lane.ai").pos, line.pos, atol=1e-3)


def test_out_of_the_pits_the_ai_follows_a_hairpin_round():
    """The lane ends 5 m before a bend of 15 m radius: the way back to the racing line stays on the road."""
    ctx = track(radius=15.0)
    lane = way(1, [(100, 0), (140, -20), (360, -20), (395, 0)], highway="raceway")
    built = pit_lane.line_through(ctx.line, pit_lane.lane(venue([lane]), ctx).drive.xy, ctx)
    e, n, _ = ctx.frame.from_ac(built.pos)
    past = shapely.points(np.column_stack([e, n]))[(e > 396) | (n > 5)]
    assert len(past) > 5
    assert shapely.distance(shapely.LineString(ctx.xy), past).max() < HALF


def test_the_ai_keeps_to_the_tarmac_on_its_way_to_the_lane():
    """The road narrows on the lane's side just before the lane leaves it: at Spa the AI cut across the grass and a
    ripple strip there."""
    ctx = track()
    drive = pit_lane.lane(venue(), ctx).drive.xy
    grass = shapely.box(10, -HALF, 38, 0)  # what the way from the racing line to the lane cuts across
    seal = ctx.tarmac.union(shapely.LineString(drive).buffer(pit_lane.FAST_M / 2)).difference(grass)

    def out(sealed):  # how far the line is from ground a car's width can stand on
        line = pit_lane.line_through(ctx.line, drive, replace(ctx, sealed=sealed))
        e, n, _ = ctx.frame.from_ac(line.pos)
        off = shapely.distance(seal.buffer(-pit_lane.CAR_HALF_M), shapely.points(np.column_stack([e, n])))
        return off[(e > -20) & (e < 100) & (n < 20)].max(), line

    cut, _ = out(None)
    kept, line = out(seal)
    assert cut > 1.0 and kept < 0.1
    heading = np.unwrap(np.arctan2(line.extra[:, 15], line.extra[:, 13]))
    assert np.abs(np.diff(heading)).max() < 0.35  # with no kink in it


def test_the_ai_has_room_to_drift_where_the_tarmac_is_wide_enough():
    """At Spa the cars ran up to a metre beside a line that only just had room for their wheels (30 Dec 2026)."""
    x = np.arange(0.0, 200.0)
    line, free = np.column_stack([x, 0 * x + 1.5]), np.ones((200, 1))
    wide, narrow = shapely.box(-50, 0, 100, 8), shapely.box(99, 0, 250, 3)  # 1.5 m from the edge in both
    at = pit_lane._on_seal(line, free, wide.union(narrow), pit_lane.SEAL_ROOM_M, pit_lane.ROOM_REACH_M)
    assert at[20:80, 1] == pytest.approx(pit_lane.SEAL_ROOM_M, abs=0.06)
    assert at[130:, 1] == pytest.approx(1.5, abs=0.01)  # as far from both edges as it can be
    far = pit_lane._on_seal(line - (0, 1.5), free, wide, pit_lane.SEAL_ROOM_M, pit_lane.ROOM_REACH_M)
    assert far[:, 1] == pytest.approx(0.0)  # a lane that starts over grass isn't pulled to tarmac it never meets


def test_the_lane_stops_short_of_a_bridge_it_hasnt_got():
    """The Nordschleife's lane runs over the road's own two bridges, where only the road has a deck."""
    ctx = track()

    def ground(e, n):  # a road 5 m down under the lane, 10 m wide with banks 5 m wide, at 100 m
        away = np.abs(np.asarray(e, float) - 100.0)
        return np.where(np.asarray(n, float) < -8, -np.clip(10.0 - away, 0.0, 5.0), 0.0)

    under = shapely.box(95, -60, 105, 60)
    whole = pit_lane.lane(venue(), ctx).drive.xy
    assert np.allclose(pit_lane.lane(venue(), replace(ctx, ground=ground)).drive.xy, whole)  # a way of its own, filled
    cut = pit_lane.lane(venue(), replace(ctx, ground=ground, crossing=under)).drive.xy
    assert 122 < cut[0, 0] < 130 and np.allclose(cut[-1], whole[-1])
    level = pit_lane.lane(venue(), replace(ctx, crossing=under)).drive.xy  # a road on the level crosses it
    assert np.allclose(level, whole)


def test_a_layout_that_misses_the_way_into_the_pits_goes_round_to_it_by_the_main_lap():
    """Cadwell Park's Club Circuit cuts across before the lane's entry: its AI's line ran 400 m over the grass."""
    main, short = track(), track(straight=200.0, east=200.0)  # turns back at 200 m, where the lane leaves at 40
    drive = pit_lane.lane(venue(), main).drive.xy
    roads = shapely.union_all([shapely.LineString(xy) for xy in (main.xy, short.xy, drive)])

    def off(ctx):
        line = pit_lane.line_through(short.line, drive, ctx)
        e, n, _ = ctx.frame.from_ac(line.pos)
        return line, e, shapely.distance(roads, shapely.points(np.column_stack([e, n])))

    line, e, far = off(replace(short, loop=main))
    assert far.max() < HALF
    assert e.min() < -RADIUS / 2 and e[0] > 200  # from the short lap, round the main one's west end
    round_it = e < 40
    assert (line.extra[round_it, 0] * 3.6 <= pit_lane.OFF_LAP_KMH + 0.1).all() and (line.extra[round_it, 0] > 5).all()
    assert (line.extra[round_it, 5:7] == pit_lane.FAST_M / 2).all()
    assert off(short)[2].max() > 3 * HALF  # with no main lap to go by


def test_each_box_is_a_pit_and_a_reversed_layout_has_none():
    ctx = track()
    ctx.records["pit_lane"] = records = pit_lane.plan(venue(areas=[APRON]), ctx)
    dummies = pit_lane.layout(ctx, FORWARD).dummies
    assert [d.name for d in dummies] == [f"AC_PIT_{k}" for k in range(len(of(records, "box")))]
    assert dummies[0].forward == pytest.approx([1.0, 0.0, 0.0], abs=0.01) and dummies[0].position[1] > 0.2
    back = pit_lane.layout(ctx, REVERSE)
    assert back.dummies == [] and back.ai_lines == {}


def test_garages_have_doors_on_the_lane_and_an_upper_storey():
    ctx = track()
    v = venue(areas=[APRON], buildings=[GARAGES, UPPER, way(6, [(150, 30), (160, 30), (160, 40), (150, 30)], None,
                                                            building="house")])
    ctx.records["pit_lane"] = pit_lane.plan(v, ctx)
    records = pit_buildings.plan(v, ctx)
    assert [(r["item"], r["storeys"]) for r in records] == [("garages", 1), ("upper", 2)]
    built = pit_buildings.build(records, ctx)
    for m in built.meshes:
        m.validate()
    by = {m.name: m for m in built.meshes}
    doors = by["PITBUILDING_DOORS"]
    assert np.allclose(-doors.positions[:, 2], -32.0) and np.allclose(doors.normals[:, 2], -1.0)  # facing north
    assert len(doors.positions) == 4 * round(200 / pit_buildings.BAY_M)
    top = by["PITBUILDING_GLASS"].positions[:, 1].max()
    assert top == pytest.approx(2 * pit_buildings.STOREY_M["garages"], abs=0.01)
    assert not by["1WALL_PITBUILDINGS"].renderable
    assert built.zones.contains(shapely.Point(200, -37))


def test_doors_go_down_to_a_sloping_ground():
    ctx = track()
    ctx.ground = lambda e, n: 0.01 * np.asarray(e, float)  # 2 m of fall along the garages
    v = venue(areas=[APRON], buildings=[GARAGES])
    ctx.records["pit_lane"] = pit_lane.plan(v, ctx)
    by = {m.name: m for m in pit_buildings.build(pit_buildings.plan(v, ctx), ctx).meshes}
    p = by["PITBUILDING_DOORS"].positions
    above = p[:, 1] - 0.01 * p[:, 0]
    storey = pit_buildings.STOREY_M["garages"]
    assert np.allclose(np.minimum(np.abs(above), np.abs(above - storey)), 0.0, atol=0.03)
    assert by["PITBUILDING_ROOF"].positions[:, 1].max() >= p[:, 1].max() - 0.05


def test_a_speed_board_goes_to_the_other_side_where_this_one_is_sealed():
    ctx = track()
    records = pit_lane.plan(venue(areas=[APRON]), ctx)
    here = pit_lane.build(records, ctx)
    board = next(m for m in here.meshes if m.name == "PIT_BOARDS").positions
    ctx.tarmac = ctx.tarmac.union(shapely.box(0, -80, 400, -24))  # everything south of the lane
    there = next(m for m in pit_lane.build(records, ctx).meshes if m.name == "PIT_BOARDS").positions
    assert len(there) == len(board)
    assert (-there[:, 2]).min() > -24.0


def test_a_tower_named_by_the_facts_has_estimated_storeys():
    ctx = track()
    tower = way(7, [(50, -35), (62, -35), (62, -47), (50, -47), (50, -35)], None, building="yes")
    v = venue(buildings=[tower], facts={"pit_buildings": [{"way": 7, "kind": "tower"}]})
    ctx.records["pit_lane"] = pit_lane.plan(v, ctx)
    (record,) = pit_buildings.plan(v, ctx)
    assert record["item"] == "tower" and record["estimated"] == ["storeys"]
    assert {"PITBUILDING_GLASS", "PITBUILDING_ROOF"} <= {m.name for m in pit_buildings.build([record], ctx).meshes}


def test_a_footbridge_into_the_garages_makes_them_two_storeys():
    ctx = track()
    plain = GARAGES | {"tags": {"name": "Pit Garages"}}  # no storeys mapped
    over = {"kind": "path", "relation": "over", "structure": {"deck": [[200, 20], [200, -37]]}}
    v = venue(areas=[APRON], buildings=[plain], facts={"paths_over": [over]})
    ctx.records["pit_lane"] = pit_lane.plan(v, ctx)
    garages, = pit_buildings.plan(v, ctx)
    assert garages["storeys"] == 2 and "storeys" in garages["estimated"]


def test_a_door_goes_down_to_the_lowest_ground_along_its_bay():
    ctx = track()
    ctx.ground = lambda e, n: -0.1 * np.abs(np.sin(np.asarray(e, float) * np.pi / 3.0))  # a dip in the middle of a bay
    v = venue(areas=[APRON], buildings=[GARAGES])
    ctx.records["pit_lane"] = pit_lane.plan(v, ctx)
    by = {m.name: m for m in pit_buildings.build(pit_buildings.plan(v, ctx), ctx).meshes}
    p = by["PITBUILDING_DOORS"].positions
    feet = p[p[:, 1] < 1.0]
    assert (feet[:, 1] < ctx.ground(feet[:, 0], 0.0) + 0.02).all() and feet[:, 1].min() > -0.25
