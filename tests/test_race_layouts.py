"""A race track's layouts (`core.race.layouts`): walks over the loop and its links."""

import dataclasses

import numpy as np
import pytest
import shapely

from mapcreator.core import centreline as cl
from mapcreator.core import circuit, race
from mapcreator.core.layout import gate_distances, grid
from mapcreator.core.race import cameras, layouts
from mapcreator.core.scene import LocalFrame

E0, N0 = 520000.0, 5380000.0


def ground(e, n):
    """A plane falling to the east: any road on it is flat across to the east and north."""
    return 100.0 - 0.02 * (np.asarray(e, float) - E0) + 0.01 * (np.asarray(n, float) - N0)


def loop_xy(w=600.0, h=300.0, r=60.0):
    """A rounded rectangle driven anticlockwise, from the middle of its south side."""
    out = [np.array([[w / 2, 0.0]])]
    for cx, cy, a0 in ((w - r, r, -90), (w - r, h - r, 0), (r, h - r, 90), (r, r, 180)):
        a = np.radians(np.linspace(a0, a0 + 90, 19))
        out.append(np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)]))
    return np.vstack([*out, out[0]]) + [E0, N0]


def context(start_m=20.0, half=5.0):
    line = cl.smooth(loop_xy(), closed=True)
    n = len(line.s)
    left = np.column_stack([-np.sin(line.heading), np.cos(line.heading)])
    z = ground(*line.xy.T)
    fall = (z - ground(*(line.xy + left * half).T)) / half
    return race.Context(line.s, line.xy, z, line.heading, line.curvature, np.full(n, half), np.full(n, half), fall,
                        -fall, LocalFrame(E0, N0, 100.0), ground, start_m, shapely.LineString(line.xy).buffer(half),
                        race.corners(line.s, line.curvature, start_m))


# Up off the south side and back down to it, 100 m on; a short cut across the north-east corner; and the seam's.
BUMP = np.array([[400, 0], [415, 8], [440, 28], [460, 28], [485, 8], [500, 0]], float) + [E0, N0]
CUT = np.array([[600, 150], [590, 190], [500, 280], [460, 300]], float) + [E0, N0]
OVER_SEAM = np.array([[200, 0], [230, 20], [280, 40], [320, 40], [370, 20], [400, 0]], float) + [E0, N0]


def way(i, xy, **tags):
    return {"id": i, "role": "link", "tags": tags, "xy": xy.tolist(), "meets": []}


def venue(*ways, **facts):
    return race.Venue(1, "Made up", ways=list(ways), facts=facts)


def test_a_track_with_no_link_has_one_layout_and_no_records():
    ctx = context()
    found = layouts.walks(venue(), ctx)
    assert [w.key for w in found] == ["main"]
    assert layouts.road(found[0], ctx) is ctx
    assert layouts.plan(venue(), ctx) == []


def test_with_no_facts_a_layout_has_its_link_s_own_name_and_there_are_only_so_many():
    ways = [way(10 + i, BUMP - [60.0 * i, 0.0], name="Club Circuit" if i == 0 else "Made up")
            for i in range(layouts.LINKS_MAX - 1)] + [way(30 + i, CUT) for i in range(2)]
    found = layouts.walks(venue(*ways), context())
    assert len(found) == 1 + layouts.LINKS_MAX
    names = [w.name for w in found]
    assert "Made up" not in names  # several share it
    assert "Club Circuit" in names or 10 not in [w.swap.way for w in found if w.swap]


def test_each_link_makes_a_layout_named_by_the_facts_in_the_loop_s_order():
    ctx = context()
    v = venue(way(8, CUT), way(7, BUMP), layouts=[{"way": 1, "key": "cars", "name": "Car circuit"},
                                                  {"way": 7, "key": "bus_stop", "name": "Bus stop", "width_m": 8}])
    found = layouts.walks(v, ctx, both=True)
    assert [w.key for w in found] == ["cars", "bus_stop", "layout_3", "cars_rev", "bus_stop_rev", "layout_3_rev"]
    assert found[1].swap.width_m == 8 and found[2].name == "Layout 3"
    assert [w.reverse for w in found] == [False] * 3 + [True] * 3
    assert found[4].layout.key == "bus_stop_rev" and found[4].layout.reverse


@pytest.mark.parametrize("key", ["Bus stop", "../x", "twelve_chars", "x_rev"])
def test_a_layout_id_the_game_or_validation_would_refuse_is_an_error(key):
    with pytest.raises(ValueError, match="layout id"):
        layouts.walks(venue(way(7, BUMP), layouts=[{"way": 7, "key": key}]), context())


def test_a_link_drawn_the_other_way_is_the_same_layout():
    ctx = context()
    a, b = (layouts.walks(venue(way(7, xy)), ctx)[1] for xy in (BUMP, BUMP[::-1]))
    assert (a.swap.leave_m, a.swap.join_m) == pytest.approx((b.swap.leave_m, b.swap.join_m))
    assert np.allclose(a.swap.xy, b.swap.xy)


def test_a_link_that_can_t_make_a_lap_makes_no_layout():
    ctx = context()
    loose = BUMP + [0, 30]  # touches the loop nowhere
    assert len(layouts.walks(venue(way(7, loose)), ctx)) == 1
    # What it replaces holds the start line.
    assert len(layouts.walks(venue(way(7, BUMP)), context(start_m=150.0))) == 1


def test_other_links_can_be_left_out():
    ctx = context()
    v = venue(way(3, BUMP), way(4, CUT), layouts=[{"way": 4, "key": "cut", "name": "Cut"}])
    assert [w.key for w in layouts.walks(v, ctx)] == ["main", "layout_2", "cut"]
    v.facts["other_links"] = {"built": False}
    assert [w.key for w in layouts.walks(v, ctx)] == ["main", "cut"]


def test_a_named_link_square_to_the_loop_is_driven_the_way_that_keeps_the_start_line():
    # From the north side's middle to the south side's, leaning a little along the loop at both ends. That way it
    # leaves out the start line, and the other way it leans back.
    xy = np.array([[345, 300], [340, 280], [340, 20], [345, 0]], float) + [E0, N0]
    ctx = context(start_m=1400.0)
    assert [w.key for w in layouts.walks(venue(way(4, xy)), ctx)] == ["main"]
    found = layouts.walks(venue(way(4, xy), layouts=[{"way": 4, "key": "short", "name": "Short"}]), ctx)
    assert [w.key for w in found] == ["main", "short"]
    swap = found[1].swap
    assert (ctx.start_m - swap.leave_m) % ctx.length > (swap.join_m - swap.leave_m) % ctx.length


@pytest.mark.parametrize("xy, start_m", [(BUMP, 20.0), (CUT, 20.0), (OVER_SEAM, 500.0)])
def test_a_layout_is_a_closed_even_smooth_line_and_the_loop_s_own_away_from_the_link(xy, start_m):
    ctx = context(start_m)
    walk = layouts.walks(venue(way(7, xy)), ctx)[1]
    at = layouts.line(walk, ctx)
    road = layouts.road(walk, ctx)
    step = ctx.s[1]
    assert circuit.is_closed(road.xy) and circuit.crosses_itself(road.xy) == ([], [])
    assert np.allclose(np.hypot(*np.diff(road.xy, axis=0).T), step, atol=0.01 * step)
    own = at.new == 0
    index = np.round(at.route_m[own] / step).astype(int)
    for name in ("xy", "z", "curvature", "half_left", "slope_left", "slope_right"):
        a, b = getattr(road, name)[own], getattr(ctx, name)[index]
        assert np.array_equal(a, b) if name == "xy" else np.allclose(a, b, atol=1e-9)
    # The length is the loop's less what's left out, plus the link.
    want = ctx.length - (walk.swap.join_m - walk.swap.leave_m) % ctx.length + cl.cumulative(xy)[-1]
    assert road.length == pytest.approx(want, abs=4.0)
    # It follows the link, turns no tighter than a real corner, and its heading is its own direction.
    assert max(shapely.LineString(road.xy).distance(shapely.Point(p)) for p in xy) < 3.0
    assert 1 / np.abs(road.curvature).max() > 10.0
    seg = np.diff(road.xy, axis=0)
    mid = (road.heading[:-1] + road.heading[1:]) / 2
    assert np.abs(np.angle(np.exp(1j * (np.arctan2(seg[:, 1], seg[:, 0]) - mid)))).max() < 0.02
    assert np.abs(np.diff(road.heading)).max() < 0.15
    assert road.heading[-1] - road.heading[0] == pytest.approx(2 * np.pi)
    # On the ground, across as well as along.
    assert np.allclose(road.z, ground(*road.xy.T), atol=0.02)
    # The start line is the same place.
    assert road.beside(road.start_m, 0.0) == pytest.approx(ctx.beside(ctx.start_m, 0.0), abs=1e-3)


def test_a_link_takes_its_own_width_and_leaves_the_loop_s():
    ctx = context()
    v = venue(way(7, BUMP, width="8"))
    at = layouts.line(layouts.walks(v, ctx)[1], ctx)
    on = at.half_left[at.link]
    assert on[len(on) // 2] == pytest.approx(4.0) and on[0] > 4.5
    assert np.all(at.half_left[~at.link] > 4.5)


def test_a_place_left_out_has_no_station():
    ctx = context()
    at = layouts.line(layouts.walks(venue(way(7, BUMP)), ctx)[1], ctx)
    assert at.station(ctx.beside(150.0, 0.0)) is None
    assert at.station(ctx.beside(50.0, 0.0)) == pytest.approx(50.0, abs=1e-6)


def test_both_layouts_have_the_same_grid_and_both_ways_their_gates():
    ctx = context()
    walk = layouts.walks(venue(way(7, BUMP)), ctx)[1]
    road = layouts.road(walk, ctx)
    ahead, back = layouts.model(road), layouts.model(road, reverse=True)
    assert ahead.closed and back.closed and ahead.length == back.length
    assert ahead.at(30.0)["half_left"] == back.at(back.length - 30.0)["half_right"]
    main = layouts.model(ctx)
    ahead.start_m = main.start_m = ctx.start_m  # the real line, as `race_track.drives` sets it
    for d, off in grid(ahead):
        assert (ahead.at(d)["e"], ahead.at(d)["n"]) == pytest.approx((main.at(d)["e"], main.at(d)["n"]), abs=1e-6)
    assert len(gate_distances(ahead, [])) == 3


def test_each_layout_has_replay_cameras_of_its_own():
    ctx = context()
    v = venue(way(7, BUMP))
    records = cameras.plan(v, ctx)
    assert {r.get("layout") for r in records} == {None, "layout_2"}
    for key, road in ((None, ctx), ("layout_2", layouts.road(layouts.walks(v, ctx)[1], ctx))):
        for direction in ("forward", "reverse"):
            own = [r for r in records if (r.get("layout"), r["direction"]) == (key, direction)]
            assert sum((r["to_m"] - r["from_m"]) % road.length for r in own) == pytest.approx(road.length, abs=1.0)
            for r in own:
                on = r["from_m"] + (r["to_m"] - r["from_m"]) % road.length * 0.8
                p = road.at((road.start_m + (on if direction == "forward" else -on)) % road.length)
                assert np.hypot(r["at"][0] - p["e"], r["at"][1] - p["n"]) < 120


def test_the_pieces_only_one_layout_uses_are_clear_of_the_other():
    ctx = context()
    walk = layouts.walks(venue(way(7, BUMP)), ctx)[1]
    p = layouts.pieces(walk, ctx)
    link, loop = (shapely.LineString(p[k]["xy"]).buffer(4.9, cap_style="flat") for k in ("link", "loop"))
    assert not link.intersects(shapely.LineString(ctx.xy).buffer(4.9))
    assert not loop.intersects(shapely.LineString(layouts.road(walk, ctx).xy).buffer(4.9))
    assert 110 < p["loop"]["route_m"][0] < p["loop"]["route_m"][-1] < 190


@pytest.mark.parametrize("xy, start_m, ends", [(BUMP, 20.0, (100.0, 200.0)), (OVER_SEAM, 500.0, (1583.0, 100.0))])
def test_a_link_opens_off_the_side_it_leaves_by_near_each_of_its_ends(xy, start_m, ends):
    ctx = context(start_m)
    found = layouts.mouths(layouts.walks(venue(way(7, xy)), ctx)[1], ctx)
    assert [side for side, _, _ in found] == ["L", "L"]
    for d in ends:  # each mouth lies between the link's end and 60 m into the piece it replaces
        assert any(circuit.gap(m, d, ctx.length, True) < 60 for _, a, b in found for m in [(a + b) / 2])
    assert all(5 < b - a < 60 for _, a, b in found)


def test_a_link_that_never_leaves_the_loop_s_tarmac_closes_nothing_off():
    ctx = context()
    v = venue(way(7, np.array([[400, 0], [410, 2], [420, 2], [430, 0]], float) + [E0, N0]))
    assert layouts.pieces(layouts.walks(v, ctx)[1], ctx) is None
    assert [r["cones"] for r in layouts.plan(v, ctx)] == [[], []]


def test_cones_close_the_piece_a_layout_doesn_t_use_and_never_its_own_road():
    ctx = context()
    v = venue(way(7, BUMP), way(8, CUT))
    ctx.records["layouts"] = layouts.plan(v, ctx)
    found = layouts.walks(v, ctx, both=True)
    assert [len(r["cones"]) > 0 and r["estimated"] for r in ctx.records["layouts"]] == [True] * 3
    for w in found:
        made = layouts.layout(ctx, w.layout)
        (mesh,) = made.meshes
        mesh.validate()
        assert not mesh.name[0].isdigit()  # no collider
        e, n, h = ctx.frame.from_ac(mesh.positions)
        assert np.all(h > ground(e, n) - 0.02) and np.all(h < ground(e, n) + 0.75)
        own = shapely.LineString(layouts.road(w, ctx).xy).buffer(4.9)
        assert not shapely.intersects_xy(own, e, n).any()
        a, b, c = (mesh.positions[mesh.triangles[:, k]] for k in range(3))
        face = np.cross(b - a, c - a)
        assert np.all((face * mesh.normals[mesh.triangles[:, 0]]).sum(axis=1) > 0)
    # The same cones whichever way it's driven.
    a, b = (layouts.layout(ctx, w.layout).meshes[0].positions for w in (found[1], found[4]))
    assert np.array_equal(a, b)


def test_symmons_plains_facts_name_its_two_layouts():
    from mapcreator.providers import venues

    v = race.Venue(141008363, "Symmons Plains", ways=[way(219074167, BUMP)], facts=venues.load(141008363))
    cars, bus_stop = layouts.walks(v, context())
    assert (cars.key, bus_stop.key, bus_stop.swap.width_m) == ("cars", "bus_stop", 10.0)


def test_the_link_is_cut_as_a_level_road_from_the_loop_to_the_loop():
    ctx = context()
    found = layouts.patches(venue(way(7, BUMP, width="8")), ctx)
    assert len(found) == 1 and found[0].key == "LINK"
    shape = found[0].outline
    assert shapely.LineString(BUMP[1:-1]).buffer(2.0).within(shape.union(ctx.tarmac))
    # It reaches the loop's tarmac at both ends, with nothing between.
    assert shape.union(ctx.tarmac).geom_type == "Polygon"
    e, n = BUMP[2]
    assert float(found[0].height(e, n)) == pytest.approx(float(ground(e, n)), abs=0.1)
    assert layouts.patches(venue(), ctx) == []


def test_the_link_s_road_has_no_steps_along_it():
    ctx = context()
    v = venue(way(7, BUMP))
    (patch,) = layouts.patches(v, ctx)
    at = layouts.line(layouts.walks(v, ctx)[1], ctx)
    link = shapely.LineString(at.xy[at.link])
    p = shapely.get_coordinates(link.interpolate(np.arange(5.0, link.length - 5.0, 0.1)))
    # The ground is a plane that falls at most 2.3% whichever way the road runs.
    grade = np.diff(patch.height(p[:, 0], p[:, 1])) / 0.1
    assert np.abs(grade).max() < 0.03 and np.abs(np.diff(grade)).max() < 0.005


def test_a_link_meets_the_loop_at_its_own_slope_whatever_the_verge_does():
    """In the game a car went light where the bus stop rejoined: it climbed out of the verge onto the loop's edge."""
    ctx = context()
    line = shapely.LineString(ctx.xy)

    def dipped(e, n):  # the plane, falling away beside the loop's tarmac to 0.25 m below it and back
        off = shapely.distance(line, shapely.points(np.ravel(e), np.ravel(n))).reshape(np.shape(e)) - 5.0
        return ground(e, n) - 0.25 * np.exp(-(((off - 4.0) / 2.0) ** 2)) * (off > 0)

    ctx.ground = dipped
    v = venue(way(7, BUMP))
    (patch,) = layouts.patches(v, ctx)
    at = layouts.line(layouts.walks(v, ctx)[1], ctx)
    on = np.flatnonzero(at.link)
    xy, heading = at.xy[on], np.unwrap(np.arctan2(*np.gradient(at.xy[on], axis=0).T[::-1]))
    for wheel in (-0.8, 0.0, 0.8):
        p = xy + wheel * np.column_stack([-np.sin(heading), np.cos(heading)])
        p = shapely.get_coordinates(shapely.LineString(p).interpolate(np.arange(0.0, len(p) - 2, 0.25)))
        # What's driven: the loop on its tarmac, and the link beside it.
        z = np.where(shapely.contains_xy(ctx.tarmac, *p.T), ground(*p.T), patch.height(*p.T))
        grade = (z[4:] - z[:-4]) / 1.0
        assert np.abs(grade[4:] - grade[:-4]).max() < 0.012  # over a metre; 0.03 and more was the jolt


def test_a_link_climbs_a_bank_to_the_loop_without_throwing_the_cars_up():
    """In the game every car went light at Sydney's Druitt layout, where the ground rises 1.4 m just before the loop."""
    ctx = context()
    line = shapely.LineString(ctx.xy)

    def banked(e, n):  # the loop on a bank, whose side falls 1 m in 6 m from the tarmac's edge
        off = shapely.distance(line, shapely.points(np.ravel(e), np.ravel(n))).reshape(np.shape(e)) - 5.0
        return ground(e, n) - np.clip(off / 6.0, 0.0, 1.0)

    ctx.ground = banked
    v = venue(way(7, BUMP))
    (patch,) = layouts.patches(v, ctx)
    at = layouts.line(layouts.walks(v, ctx)[1], ctx)
    p = shapely.LineString(at.xy[at.link])
    p = shapely.get_coordinates(p.interpolate(np.arange(0.0, p.length, 1.0)))
    z = patch.height(*p.T)
    bend = (z[10:] - 2 * z[5:-5] + z[:-10]) / 25.0  # over 10 m
    assert np.abs(bend).max() < 1 / 250.0  # 1 / 100 and more before
    # It still lies on the open ground halfway, and on the loop at its ends.
    assert abs(z[len(z) // 2] - banked(*p[len(z) // 2])) < 0.4
    assert abs(z[0] - banked(*p[0])) < 0.05


def test_the_pipeline_drives_each_layout_and_closes_the_link_to_the_others():
    from mapcreator.core import package
    from mapcreator.pipeline import race_track

    ctx = context()
    v = venue(way(7, BUMP), layouts=[{"way": 1, "key": "cars"}, {"way": 7, "key": "bus_stop"}])
    assert race_track.drives(venue(), ctx, "both") is None  # one way round: as any circuit
    assert [lay.key for lay, *_ in race_track.drives(v, ctx, "forward")] == ["cars", "bus_stop"]
    assert [lay.key for lay, *_ in race_track.drives(v, ctx, "reverse")] == ["cars_rev", "bus_stop_rev"]
    ctx.records["layouts"] = layouts.plan(v, ctx)
    for lay, road, _ in race_track.drives(v, ctx, "both"):
        shut = race_track.closed_keys(lay, ctx)
        assert shut == ({"BYPASS"} if "bus_stop" in lay.key else {"LINK"})
        # Every layout starts at the one start line.
        at = np.interp(road.start_m, road.d, road.e), np.interp(road.start_m, road.d, road.n)
        assert np.hypot(at[0] - ctx.beside(ctx.start_m, 0)[0], at[1] - ctx.beside(ctx.start_m, 0)[1]) < 0.6
    text = package.surfaces_ini(race=["LINK"], closed=["LINK"])
    assert text.split("KEY=LINK")[1].count("IS_VALID_TRACK=0") == 1
    assert "IS_VALID_TRACK=1" in package.surfaces_ini(race=["LINK"]).split("KEY=LINK")[1]


def test_a_links_layout_has_its_ai_line_on_the_ground_as_built():
    """Where a link leaves the loop there may be a crest between its middle and its edge, which its own crossfall, read
    from middle to edge, misses: at Cadwell Park the line was 13 cm too low."""
    from mapcreator.core import ai_line
    from mapcreator.pipeline import race_track

    def crested(e, n):
        off = np.hypot(np.asarray(e, float) - (E0 + 440), np.asarray(n, float) - (N0 + 28))
        return ground(e, n) + 0.13 * np.clip(1 - off / 10, 0, 1)

    ctx = context()
    e, n = E0 + np.array([438.0, 440.0, 500.0, 520.0]), N0 + np.array([28.0, 30.0, 0.0, 0.0])
    pos = ctx.frame.to_ac(e, n, ground(e, n) + ai_line.LIFT_M)
    pos[3, 1] -= 4.0  # on a road under a bridge: left alone
    line = ai_line.AiLine(pos, np.arange(4.0), np.zeros((4, 18)))
    placed = race_track.on_ground(line, dataclasses.replace(ctx, ground=crested))
    lift = placed.pos[:, 1] + ctx.frame.h0 - crested(e, n)
    assert lift[:3] == pytest.approx(ai_line.LIFT_M) and lift[3] == pytest.approx(ai_line.LIFT_M - 4.0)
    assert (placed.pos[:, [0, 2]] == pos[:, [0, 2]]).all() and (line.pos == pos).all()


def test_the_piece_a_link_replaces_has_its_own_surface_and_the_edge_line_opens_for_the_link():
    from mapcreator.core.scene import Mesh
    from mapcreator.pipeline import race_track

    ctx = context()
    v = venue(way(7, BUMP))
    left = np.column_stack([-np.sin(ctx.heading), np.cos(ctx.heading)])
    rows = np.stack([ctx.xy + left * 5.0, ctx.xy - left * 5.0], axis=1).reshape(-1, 2)
    pos = ctx.frame.to_ac(rows[:, 0], rows[:, 1], ground(*rows.T)).astype(np.float32)
    k = 2 * np.arange(len(ctx.s) - 1)[:, None]
    tri = np.concatenate([k + [0, 1, 3], k + [0, 3, 2]])
    road = Mesh("1ROAD_000", "road_race", pos, np.tile([0, 1, 0], (len(pos), 1)).astype(np.float32),
                np.zeros((len(pos), 2), np.float32), tri)
    out = race_track.split_bypass(v, ctx, [road])
    assert [m.name for m in out] == ["1ROAD_000", "1BYPASS_000"]
    assert sum(len(m.triangles) for m in out) == len(tri)
    for m in out:
        m.validate()
    own = layouts.pieces(layouts.walks(v, ctx)[1], ctx)["loop"]["route_m"]
    assert len(out[1].triangles) == pytest.approx(2 * len(own), abs=4)
    assert race_track.split_bypass(venue(), ctx, [road]) == [road]
    # The link is on the loop's left.
    mouths = layouts.mouths(layouts.walks(v, ctx)[1], ctx)
    gaps = race_track.edge_gaps(v, ctx.s, ctx.xy, ctx.heading, mouths)
    assert gaps["L"].any() and not gaps["R"].any()


def test_links_a_third_one_joins_within_metres_come_nearer_each_other():
    """In the game cars went light at Queensland Raceway's Sprint layout, whose link is a few metres of its own between
    two others, one 0.4 m above the other."""
    d = np.arange(0.0, 101.0)
    xy = np.column_stack([d, 0.0 * d])
    off = np.where((d > 48) & (d < 53), 1.0, -1.0)
    lies_on = np.where(d <= 48, 1, 2)
    step = 0.4 / (1 + np.exp(-(d - 50.5)))
    (low, high) = layouts._too_sharp(d, step, off, lies_on, xy)
    assert (low[0], low[1], high[0], high[1]) == (0, 48.0, 1, 53.0)
    assert low[3] == pytest.approx(0.2, abs=0.01) and high[3] == pytest.approx(-0.2, abs=0.01)
    # The loop stays as it is, and what it joins moves all the way; nothing moves where the road is gentle already.
    ((which, *_, much),) = layouts._too_sharp(d, step, off, np.where(d <= 48, 0, 2), xy)
    assert which == 1 and much == pytest.approx(-0.4, abs=0.02)
    assert layouts._too_sharp(d, step, off, np.zeros(101, int), xy) == []
    assert layouts._too_sharp(d, 0.02 * d, off, lies_on, xy) == []


def test_a_link_leans_into_its_bends_and_as_the_loop_does_where_they_meet():
    ctx = context()
    v = venue(way(7, BUMP))
    (patch,) = layouts.patches(v, ctx)
    at = layouts.line(layouts.walks(v, ctx)[1], ctx)
    own = shapely.LineString(at.xy[at.link])

    def lean(d):  # its rise to the left per metre, beyond the ground's own
        p, q = (np.array(own.interpolate(d + k).coords[0]) for k in (-0.5, 0.5))
        left = np.array([-(q - p)[1], (q - p)[0]]) * 3.0
        a, b = ((p + q) / 2 + left, (p + q) / 2 - left)
        return float(patch.height(*a) - patch.height(*b)) / 6.0

    # Off the loop to the left, round to the right over the top of the bump, and left again to join.
    middle = own.length / 2
    assert lean(middle) == pytest.approx(layouts.LEAN, abs=0.004)  # down to the right, the bend's inside
    # At the ends it's the loop's own: level here, where the ground falls along the road and 1% across it.
    assert abs(lean(1.0) - 0.01) < 0.01 and abs(lean(own.length - 1.0) - 0.01) < 0.01
    # It turns over gently: no more than 5 points in 20 m, a race track's limit being 7.5.
    leans = np.array([lean(d) for d in np.arange(1.0, own.length - 1.0, 1.0)])
    assert np.abs(leans[20:] - leans[:-20]).max() < 0.05


def test_a_link_round_a_banked_oval_has_all_of_it_and_joins_it_with_no_step():
    from tests.test_race_banking import FACT, oval

    ctx = context()
    # North of the loop, joined to its north side (which runs west) by two short roads: off, round it and back.
    middle = [E0 + 300, N0 + 460]
    ring = oval()[1] * 0.6 + middle
    stretches = [{**f, "xy": np.asarray(f["xy"]) * 0.6 + middle} for f in FACT]
    leave, join = (int(np.argmin(np.hypot(*(ring[:-1] - (E0 + x, N0 + 388)).T))) for x in (335, 270))
    way = np.roll(ring[:-1], -leave, axis=0)[:(join - leave) % (len(ring) - 1) + 1][::15]
    link = np.vstack([[E0 + 350, N0 + 300], [E0 + 335, N0 + 330], way, [E0 + 270, N0 + 330], [E0 + 255, N0 + 300]])
    own = {"id": 9, "tags": {}, "meets": []}
    v = race.Venue(1, "Made up", ways=[{**own, "role": "raceway", "xy": np.vstack([ring[::15], ring[-1:]])},
                                       {**own, "role": "link", "pieces": [7, 9, 8], "xy": link}],
                   facts={"ovals": [{"way": 9, "width_m": 18.0, "banking": {"stretches": stretches}}]})
    (_, walk) = layouts.walks(v, ctx)
    assert walk.swap.oval.way == 9
    at = layouts.line(walk, ctx)
    far = at.link & (at.xy[:, 1] > N0 + 440)
    assert np.allclose(at.half_left[far] + at.half_right[far], 18.0)  # as wide as the oval on it
    found = layouts.patches(v, ctx)
    assert [p.id for p in found][:1] == ["oval_0"] and found[0].folds and found[0].outline.interiors
    # Its flat is read from the elevation data where there is some: the ground as built is coarse this far from the road.
    raised = layouts.patches(v, dataclasses.replace(ctx, bare=lambda e, n: ground(e, n) + 2.0))[0]
    assert float(raised.height(*at.xy[far][0]) - found[0].height(*at.xy[far][0])) == pytest.approx(2.0, abs=0.01)
    assert layouts.on_oval(walk, at.xy)[far].all()
    # Along the drive line, over whichever is there: no step where the roads meet.
    p = shapely.get_coordinates(shapely.LineString(at.xy[at.link]).interpolate(np.arange(0.0, 900.0, 0.5)))
    z = np.full(len(p), np.nan)
    for patch in found:
        on = shapely.intersects_xy(patch.outline, *p.T)
        z[on] = patch.height(*p[on].T)
    on = shapely.intersects_xy(ctx.tarmac, *p.T)
    z[on] = ground(*p[on].T)
    assert np.isfinite(z).all() and np.abs(np.diff(z)).max() < 0.08  # 16% at the very most, off the bank's side


def test_a_link_between_two_near_stretches_of_the_loop_goes_from_edge_to_edge():
    """Cadwell Park's Club Hairpin joins two roads 7 m apart, one 0.6 m the higher: the link had a step half-way over."""
    line = cl.smooth(loop_xy(h=24.0, r=12.0), closed=True)  # the two long sides are 24 m apart, 12 m from edge to edge
    n, half = len(line.s), 6.0
    high = np.clip((line.xy[:, 1] - N0) / 24.0, 0.0, 1.0)
    z = 100.0 + 0.8 * high * high * (3 - 2 * high)
    ctx = race.Context(line.s, line.xy, z, line.heading, line.curvature, np.full(n, half), np.full(n, half), np.zeros(n),
                       np.zeros(n), LocalFrame(E0, N0, 100.0), ground, 20.0, shapely.LineString(line.xy).buffer(half),
                       race.corners(line.s, line.curvature, 20.0))
    across = np.arange(0.0, 24.01, 0.25)
    y = layouts._carried_on(ctx, shapely.points(np.column_stack([np.full(len(across), E0 + 300.0), N0 + across])))
    assert y[across <= half] == pytest.approx(100.0, abs=0.02) and y[across >= 24 - half] == pytest.approx(100.8, abs=0.02)
    assert np.abs(np.diff(y)).max() < 0.03
    # Out past the last of the loop's roads there's only the one to follow.
    out = layouts._carried_on(ctx, shapely.points([[E0 + 300.0, N0 - 15.0], [E0 + 300.0, N0 + 39.0]]))
    assert out == pytest.approx([100.0, 100.8], abs=0.02)
