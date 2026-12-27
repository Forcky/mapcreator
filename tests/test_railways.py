"""Railway lines and level crossings (`core.railways`): which lines are drawn and which crossings found, what controls
each and whose word that is, the line's heights beside a road and over the ground, the rails flush with the road,
where the signs, signals, booms and holding lines stand, the providers, and the whole route and mesh stages."""

import json
import math

import numpy as np
import pytest
import shapely

from mapcreator import config
from mapcreator.core import railways as rw
from mapcreator.core import signals, textures
from mapcreator.core.rail_and_paths import LineWay
from mapcreator.core.scene import LocalFrame
from mapcreator.providers.nsw import level_crossings as nsw
from mapcreator.providers.wa import level_crossings as wa
from mapcreator.providers.osm import index, overpass
from mapcreator.providers.tas_list import level_crossings as tas
from mapcreator.regions import TASMANIA, australia

TAS_RECORDS = tas.records  # `conftest.py` stubs it for every test

FRAME = LocalFrame(0.0, 0.0, 0.0)
HALF = 3.2
ROUTE = np.column_stack([np.arange(0.0, 1001.0, 50.0), np.zeros(21)])  # due east
ROUTE_NODES = list(range(100, 121))
ROAD_NODES = {n: tuple(p) for n, p in zip(ROUTE_NODES, ROUTE)}


def line(nodes, xy, **tags):
    return LineWay(list(nodes), np.asarray(xy, float), {"railway": "rail", **tags})


def across(x, node, *, half=300.0, first=1, **tags):
    """A line due north over the route at `x`, sharing `node` with it (None: no node shared)."""
    mid = [node] if node is not None else []
    pts = [(x, -half), *([(x, 0.0)] if mid else []), (x, half)]
    return line([first, *mid, first + 1], pts, **tags)


def find(ways, **kw):
    return rw.find(ways, ROAD_NODES, ROUTE, ROUTE_NODES, **kw)


# -- which lines and crossings -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("tags, kind", [
    ({"railway": "rail"}, "rail"), ({"railway": "disused"}, "disused"), ({"railway": "tram"}, "tram"),
    ({"railway": "abandoned"}, None), ({"railway": "rail", "tunnel": "yes"}, None),
    ({"railway": "disused", "highway": "cycleway"}, None), ({"railway": "platform"}, None),
])
def test_lines_that_were_lifted_or_run_in_a_tunnel_are_never_drawn(tags, kind):
    assert rw.drawn_kind(tags) == kind


def test_a_shared_node_is_a_crossing_and_a_bridge_is_not():
    doc = find({1: across(500.0, 110), 2: across(300.0, None, first=5, bridge="yes"),
                3: across(700.0, 114, first=9, railway="abandoned")})
    assert [c["xy"] for c in doc["crossings"]] == [[500.0, 0.0]]
    assert doc["crossings"][0]["control"] == rw.UNKNOWN and doc["crossings"][0]["control_from"] is None
    assert {p["way_id"] for pieces in doc["lines"] for p in pieces} == {1, 2}


def test_a_node_past_the_end_of_the_route_is_not_on_it():
    doc = rw.find({1: across(1200.0, 999)}, {**ROAD_NODES, 999: (1200.0, 0.0)}, ROUTE, [*ROUTE_NODES, 999])
    assert doc["crossings"] == [] and doc["meets"][0]["route"] is False


def test_two_tracks_close_together_are_one_crossing_and_two_ways_meeting_in_the_road_are_one_track():
    nodes = {**ROAD_NODES, 200: (505.0, 0.0)}
    double = rw.find({1: across(500.0, 110), 2: across(505.0, 200, first=5)}, nodes, ROUTE, [*ROUTE_NODES, 200])
    assert [c["in_use"] for c in double["crossings"]] == [2]
    split = find({1: line([1, 110], [(500, -300), (500, 0)]), 2: line([110, 2], [(500, 0), (500, 300)])})
    assert [c["in_use"] for c in split["crossings"]] == [1]
    assert len(split["lines"]) == 1  # and one line


def test_a_crossing_with_no_shared_node_needs_the_states_record():
    ways = {1: across(480.0, None)}
    unresolved = [{"way_id": 1, "xy": [480.0, 0.0]}]
    assert find(ways, unresolved=unresolved)["crossings"] == []
    doc = find(ways, unresolved=unresolved, records=[{"xy": (490.0, 5.0), "control": rw.LIGHTS}])
    assert [(c["control"], c["control_from"]) for c in doc["crossings"]] == [(rw.LIGHTS, "record")]


@pytest.mark.parametrize("tags, control", [
    ({"crossing:barrier": "half"}, rw.BOOMS), ({"crossing:light": "yes"}, rw.LIGHTS), ({}, rw.UNKNOWN),
    ({"crossing:light": "no", "crossing:barrier": "no"}, rw.PASSIVE), ({"crossing": "uncontrolled"}, rw.PASSIVE),
    ({"traffic_sign": "AU:R1-1"}, rw.STOP),
])
def test_control_from_osm(tags, control):
    assert rw.control_of({"railway": "level_crossing", **tags}) == control


def test_the_states_record_comes_first_and_osm_fills_it_in():
    assert rw.settle_control(rw.STOP, rw.BOOMS) == (rw.STOP, "record", False)
    assert rw.settle_control(rw.LIGHTS, rw.BOOMS) == (rw.BOOMS, "record and osm", False)
    assert rw.settle_control(rw.PASSIVE, rw.STOP) == (rw.STOP, "record and osm", False)
    assert rw.settle_control(rw.PASSIVE, rw.UNKNOWN) == (rw.GIVE_WAY, "record", True)  # a guess, and says so
    assert rw.settle_control(None, rw.UNKNOWN) == (rw.UNKNOWN, None, False)


def test_gauge_from_the_tags_else_the_states():
    assert rw.gauge_m({"gauge": "1435;1067"}, 1.6) == 1.435
    assert rw.gauge_m({}, rw.state_gauge("Tasmania")) == 1.067
    assert rw.gauge_m({"gauge": "narrow"}, rw.state_gauge("")) == 1.435


# -- the line ----------------------------------------------------------------------------------------------------------

def test_the_rails_come_down_to_the_road_and_the_bed_never_sinks_under_the_ground():
    s = np.arange(0.0, 200.0, 0.5)
    ground = 10.0 + 0.4 * np.sin(s / 9.0)
    road = 9.5
    bed, head = rw.heights(s, ground, ground, ground, [(98.0, 102.0, road, road)])
    assert (bed >= ground + rw.bed_clear(s, [(98.0, 102.0, road, road)]) - 1e-9).all() and (head > bed).all()
    assert (bed >= ground + rw.BED_MIN_M - 1e-9)[np.abs(s - 100.0) > 2.0 + rw.EASE_FLAT_M].all()
    near = np.abs(s - 100.0) <= 4.0
    assert (head[near] <= np.maximum(road + rw.FLUSH_M, ground[near] + rw.BED_MIN_M + rw.RAIL_MIN_M) + 0.06).all()
    level = rw.heights(s, 0 * s, 0 * s, 0 * s, [(98.0, 102.0, 0.0, 0.0)])[1]
    assert np.allclose(level[np.abs(s - 100.0) <= 2.0], rw.FLUSH_M)  # no step on to the road
    bank = np.clip((np.abs(s - 100.0) - 10.0) / 2.0, 0.0, 1.0) * 0.6  # a bank 8 m from the road's edge
    up = rw.heights(s, bank, bank, bank, [(98.0, 102.0, 0.0, 0.0)])[1]
    assert (up >= bank + rw.RAIL_MIN_M).all() and up[196] == pytest.approx(rw.FLUSH_M)
    assert np.abs(np.diff(up, 2))[197:].max() < 0.5 * np.abs(np.diff(bank, 2)).max()
    far = np.abs(s - 100.0) > 40.0
    assert np.allclose((head - bed)[far], rw.RAIL_H)


def _flat_built(doc, road_z=0.0, ground_z=0.0):
    def road(e, n):
        return np.where(np.abs(n) <= HALF, road_z, np.nan)

    def ground(e, n):
        return np.where(np.abs(n) > HALF, ground_z, np.nan)

    footprint = shapely.box(0.0, -HALF - 2.0, 1000.0, HALF + 2.0)
    return rw.build_tracks(rw.tracks(doc, ROUTE), FRAME, ground, road, footprint)


def _along_edges(m):
    """Points along a mesh's edges: its stations are only as close as its shape needs."""
    t = m.positions[m.triangles].astype(float)
    return np.concatenate([t[:, a] + w * (t[:, b] - t[:, a]) for a, b in ((0, 1), (1, 2), (2, 0))
                           for w in np.linspace(0.0, 1.0, 41)])


def test_the_rails_cross_the_road_just_above_it_and_every_face_looks_up_or_out():
    meshes, stats = _flat_built(find({1: across(500.0, 110)}))
    assert stats["lines"] == 1 and stats["track_m"] == pytest.approx(600 - 2 * HALF, abs=3)
    road = [p for m in meshes for p in _along_edges(m) if abs(p[2]) < HALF - 0.6]
    assert len(road) and max(p[1] for p in road) == pytest.approx(rw.FLUSH_M, abs=1e-4)
    assert min(p[1] for p in road) >= -rw.TUCK_M - rw.RAIL_H - 0.2
    assert {m.material for m in meshes} == {rw.BED, rw.RAIL, rw.RUST, rw.FLUSH, "track_timber"}
    for m in meshes:
        assert not m.name[0].isdigit()  # nothing a wheel can touch
        assert np.allclose(np.linalg.norm(m.normals, axis=1), 1.0, atol=1e-3), m.material
        a, b, c = (m.positions[m.triangles[:, k]].astype(float) for k in range(3))
        assert ((np.cross(b - a, c - a) * m.normals[m.triangles[:, 0]]).sum(axis=1) >= -1e-9).all()
        if m.material.startswith("track_"):
            assert (m.normals[:, 1] > 0.9).all()


@pytest.mark.parametrize("skew", [0.0, 60.0, -90.0])
def test_ballast_and_rails_run_right_up_to_the_road_at_any_angle(skew):
    def road(e, n):  # with a fall across it and along it, and a verge that falls away
        return np.where(np.abs(n) <= HALF, 0.03 * n + 0.02 * (e - 500.0), np.nan)

    def ground(e, n):
        edge = 0.03 * np.sign(n) * HALF + 0.02 * (e - 500.0)
        return np.where(np.abs(n) > HALF, edge - 0.08 * (np.abs(n) - HALF), np.nan)

    way = line([1, 110, 2], [(500 - 3 * skew, -300), (500, 0), (500 + 3 * skew, 300)])
    meshes, _ = rw.build_tracks(rw.tracks(find({1: way}), ROUTE), FRAME, ground, road,
                                shapely.box(0.0, -HALF - 2.0, 1000.0, HALF + 2.0))
    def tops(names):
        out = []
        for m in meshes:
            if m.material in names:
                e, n, z = FRAME.from_ac(m.positions.astype(float))
                p = np.column_stack([e, n, z])[m.triangles]
                out += [q for q, up in zip(p, m.normals[m.triangles[:, 0], 1]) if up > 0.8]
        return np.array(out)
    bed, rails = tops({"track_timber"}), tops({rw.RAIL, rw.FLUSH})
    plan = shapely.unary_union([shapely.Polygon(t[:, :2]).buffer(1e-4) for t in bed])
    along = np.array([skew * 6.0, 600.0]) / np.hypot(skew * 6.0, 600.0)
    for side in (-1, 1):  # ballast on both sides, to the edge, across the whole width
        for off in np.linspace(-1.4, 1.4, 9):
            at = 500 + side * (HALF + 0.05) * along[0] / along[1] + off / along[1]
            assert plan.contains(shapely.Point(at, side * (HALF + 0.05)))
    # No ballast shows on the road but in its last half metre, and the rails stand no higher than FLUSH_M there.
    mid = bed.mean(axis=1)
    on = np.abs(mid[:, 1]) < HALF - 0.6
    assert (mid[on, 2] < road(mid[on, 0], mid[on, 1])).all()
    points = rails.reshape(-1, 3)
    on = np.abs(points[:, 1]) <= HALF
    over = points[on, 2] - road(points[on, 0], points[on, 1])
    assert (np.abs(over - rw.FLUSH_M) < 0.01).all(), (over.min(), over.max())
    # Nor do they jump beside it.
    off = (np.abs(points[:, 1]) > HALF) & (np.abs(points[:, 1]) < HALF + 1.0)
    edge = 0.03 * np.sign(points[off, 1]) * HALF + 0.02 * (points[off, 0] - 500.0)
    assert (np.abs(points[off, 2] - edge) < rw.FLUSH_M + 0.03).all()


def test_a_rail_across_a_road_thins_out_evenly_with_distance():
    for name in (rw.FLUSH, rw.FLUSH_OLD):
        a = np.asarray(textures.LIBRARY[name]())[..., 3]
        assert (a[:, 0] == 0).all() and (a[:, -1] == 0).all() and a.max() == 255
        assert a.mean() / 255 == pytest.approx((rw.RAIL_W + rw.GROOVE_W) / rw.FLUSH_W, abs=0.02)
        assert rw.materials({name})[name].kind == "alpha_blend"


def test_a_line_that_passes_a_road_it_does_not_meet_stops_short_of_it():
    meshes, stats = _flat_built(find({1: across(500.0, None)}))
    assert stats["flush_m"] == 0
    assert min(abs(p[2]) for m in meshes for p in m.positions) > HALF + 1.5


def test_a_disused_line_is_old_and_rusty_and_an_electrified_one_has_concrete_sleepers():
    old, _ = _flat_built(find({1: across(500.0, 110, railway="disused")}))
    assert {m.material for m in old} == {rw.BED, rw.RUST, rw.FLUSH_OLD, "track_old"}
    electric, _ = _flat_built(find({1: across(500.0, 110, electrified="contact_line", gauge="1435")}))
    assert "track_concrete" in {m.material for m in electric}


def test_a_tram_lies_in_the_road_it_runs_along():
    doc = find({1: line([1, 2], [(100.0, 1.0), (900.0, 1.0)], railway="tram")})
    meshes, stats = _flat_built(doc)
    assert doc["crossings"] == [] and stats["flush_m"] == pytest.approx(800, abs=2)
    assert {m.material for m in meshes} == {rw.FLUSH}
    assert max(m.positions[:, 1].max() for m in meshes) == pytest.approx(rw.FLUSH_M, abs=1e-4)


def test_light_rail_beside_the_route_is_not_drawn_along_its_kerb():
    # Gold Coast Highway (Dec 2026): it runs in the median and meets the side streets there, 30 to 100 m apart.
    def road(e, n):
        return np.where((np.abs(n) <= HALF) | (np.abs(e - 425.0) < 40.0), 0.0, np.nan)

    def flush_m(way, half):
        lines = rw.tracks(rw.find({1: way}, {2: way.xy[1]}, ROUTE, ()), ROUTE, half=half)
        return rw.build_tracks(lines, FRAME, lambda e, n: np.where(np.isfinite(road(e, n)), np.nan, 0.0), road,
                               shapely.box(0.0, -HALF - 2.0, 1000.0, HALF + 2.0))[1]["flush_m"]

    width = np.full(len(ROUTE), HALF + 2.0)
    kerb = line([1, 2, 3], [(100.0, HALF - 0.5), (425.0, HALF - 0.5), (900.0, HALF - 0.5)], railway="light_rail")
    assert flush_m(kerb, None) > 100 and flush_m(kerb, width) == 0
    over = line([1, 2, 3], [(425.0, HALF + 60.0), (425.0, HALF + 30.0), (425.0, -HALF - 60.0)], railway="light_rail")
    assert flush_m(over, width) == flush_m(over, None) > 60  # one that goes across is all there


def test_a_tram_under_the_route_s_bridge_is_not_drawn_on_it():
    # Racecourse Road's trams in Melbourne (Dec 2026), under a freeway bridge only 2 m above the ground found there.
    doc = find({1: line([1, 2], [(300.0, -200.0), (300.0, 200.0)], railway="tram"),
                2: line([3, 4], [(600.0, 1.0), (900.0, 1.0)], railway="tram", bridge="yes")})
    road = lambda e, n: np.where(np.abs(n) <= HALF, 2.0, np.nan)  # noqa: E731
    ground = lambda e, n: np.where(np.abs(n) > HALF, 0.0, np.nan)  # noqa: E731
    footprint = shapely.box(0.0, -HALF - 2.0, 1000.0, HALF + 2.0)
    lines = rw.tracks(doc, ROUTE)
    without = rw.build_tracks(lines, FRAME, ground, road, footprint)[1]["flush_m"]
    meshes, stats = rw.build_tracks(lines, FRAME, ground, road, footprint, decks=footprint)
    on_deck = np.concatenate([m.positions for m in meshes if m.material == rw.FLUSH])
    assert without == pytest.approx(300.0 + 2 * HALF, abs=2) and stats["flush_m"] == pytest.approx(300.0, abs=2)
    assert on_deck[:, 0].min() > 590.0  # the tram along the bridge, tagged as on one, is still there
    low = np.concatenate([m.positions for m in meshes if m.positions[:, 0].max() < 310.0])
    assert low[:, 1].max() < 1.0  # and the one below runs up to the bridge at the ground's height


def test_a_line_leaves_out_cliffs_and_runs_level_over_its_own_small_bridge():
    ways = {1: line([1, 2], [(0, 100), (400, 100)]), 2: line([2, 3], [(400, 100), (430, 100)], bridge="yes"),
            3: line([3, 4], [(430, 100), (1000, 100)])}

    def ground(e, n):
        z = np.where((e > 402) & (e < 428), -8.0, 0.0)
        return np.where((e > 700) & (e < 720), (n - 100) * 2.0, z)

    meshes, stats = rw.build_tracks(rw.tracks(find(ways), ROUTE), FRAME, ground, lambda e, n: np.full(np.shape(e), np.nan), None)
    top = np.concatenate([m.positions for m in meshes if m.material == "track_timber"])
    deck = top[(top[:, 0] > 402) & (top[:, 0] < 428)]
    assert len(deck) and np.allclose(deck[:, 1], rw.BED_LIFT_M, atol=0.1)
    assert not ((top[:, 0] > 704) & (top[:, 0] < 716)).any()


def _city(e, n):  # ground that rolls a little
    return 0.3 * np.sin(e / 40.0) * np.cos(n / 55.0)


def test_a_strip_keeps_the_stations_its_shape_needs_and_no_more():
    s = np.arange(0.0, 200.0, 0.2)
    z = np.where(s < 100.0, 0.0, (s - 100.0) * 0.05)  # level, then a ramp
    pts = np.stack([np.column_stack([s, np.full_like(s, y), z]) for y in (-1.0, 1.0)], axis=1)
    keep = rw.needed(s, pts, np.zeros(len(s)))
    assert np.allclose(s[keep], [0.0, 100.0, 199.8], atol=0.4)
    bend = np.stack([np.column_stack([r * np.sin(s / 300), r * np.cos(s / 300), 0 * s]) for r in (299.0, 301.0)], axis=1)
    near, far = rw.needed(s, bend, np.zeros(len(s))), rw.needed(s, bend, np.full(len(s), 300.0))
    assert 2 < far.sum() < near.sum() < 0.1 * len(s)
    for keep, loose in ((near, 0.01), (far, 0.15)):
        for k in range(2):
            back = np.column_stack([np.interp(s, s[keep], bend[keep, k, c]) for c in range(3)])
            assert np.linalg.norm(back - bend[:, k], axis=1).max() <= loose + 1e-9


def test_a_yard_and_a_city_s_trams_stay_small():
    """Forty lines side by side, each crossed by ten streets that aren't drawn: a rail yard in a city."""
    ways, nodes, off = {}, dict(ROAD_NODES), 1000
    for k in range(40):
        y = 60.0 + 4.0 * k
        ids = [off + i for i in range(11)]
        nodes.update({n: (20.0 + 96.0 * i, y) for i, n in enumerate(ids)})
        ways[k + 1] = line(ids, [nodes[n] for n in ids], railway="tram" if k % 2 else "rail")
        off += 20
    doc = rw.find(ways, nodes, ROUTE, ROUTE_NODES)
    roads = shapely.box(0.0, -HALF - 2.0, 1000.0, HALF + 2.0)
    tracks = rw.tracks(doc, ROUTE, roads=roads)
    assert len(doc["meets"]) > 300 and sum(len(t.s) for t in tracks) < 40 * 300
    meshes, stats = rw.build_tracks(tracks, FRAME, _city, lambda e, n: np.full(np.shape(e), np.nan), roads)
    assert stats["track_m"] > 38_000
    assert sum(len(m.positions) for m in meshes) < 10 * stats["track_m"]
    assert len(meshes) < 40  # by place, not by line
    bed = np.concatenate([_along_edges(m) for m in meshes if m.material == "track_timber"])
    assert (bed[:, 1] > _city(bed[:, 0], -bed[:, 2])).all()  # never under the ground it was laid on


def test_rails_too_far_from_the_road_to_see_are_left_out_and_their_bed_isn_t():
    meshes, _ = _flat_built(find({1: line([1, 2], [(0, 300), (1000, 300)])}))
    assert {m.material for m in meshes} == {rw.BED, "track_timber"}


# -- what stands at a crossing -----------------------------------------------------------------------------------------

def road(n=1001, half=HALF):
    s = np.arange(float(n))
    zero = np.zeros(n)
    return signals._Road(s, np.column_stack([s, zero]), zero, zero, np.full(n, half), np.full(n, half), zero, zero)


def planned(control, *, skew=0.0, limit=np.nan, oneway=0, blocked=None, ways=None, x=500.0, **tags):
    d = 300.0
    ways = ways or {1: line([1, 110, 2], [(x - d * math.tan(skew), -d), (x, 0), (x + d * math.tan(skew), d)], **tags)}
    doc = rw.find(ways, {**ROAD_NODES, 110: (x, 0.0)}, ROUTE, ROUTE_NODES,
                  records=[{"xy": (x, 0.0), "control": control}] if control else [])
    r = road()
    return rw.plan(doc, r, np.full(len(r.s), limit), np.full(len(r.s), oneway), blocked=blocked,
                   station_of=lambda c: c["at_m"]), r


def furnish(plan, r, sealed=True, oneway=0):
    n = len(r.s)
    return rw.furnish(plan, r, FRAME, lambda e, n_: np.where(np.abs(n_) <= HALF, 0.0, np.nan),
                      sealed=np.full(n, sealed), oneway=np.full(n, oneway))


@pytest.mark.parametrize("skew", [0.0, 0.7, -0.7])
@pytest.mark.parametrize("control", [rw.STOP, rw.BOOMS])
def test_every_post_and_line_keeps_its_distance_from_the_nearest_rail(control, skew):
    p, r = planned(control, skew=skew)
    built = furnish(p, r)
    rail = shapely.LineString([(500 - 300 * math.tan(skew), -300), (500 + 300 * math.tan(skew), 300)]).buffer(1.435 / 2)
    assert built.stats["posts"] == 2 and built.stats["holding_lines"] == 2
    for a in built.records[0]["approaches"]:
        post = a["posts"][0]
        assert rail.distance(shapely.Point(post["e"], post["n"])) >= rw.HOLD_M - 1e-6
        assert post["n"] * (1 if a["ahead"] else -1) > HALF  # on the left of the traffic it's for
        gap = (post["s"] - a["line_s"]) * (1 if a["ahead"] else -1)
        if control == rw.BOOMS:  # traffic holds before the mast
            assert gap >= rw.STOP_BACK_M - 1.0
    paint = np.concatenate([m.positions for m in built.meshes if m.material == rw.PAINT_MATERIAL])
    assert min(rail.distance(shapely.Point(x, -z)) for x, _, z in paint) >= rw.HOLD_M - 1e-3
    assert np.allclose(paint[:, 1], rw.LINE_LIFT_M, atol=1e-4)


def test_booms_are_up_and_lamps_off_and_only_the_colliders_are_solid():
    p, r = planned(rw.BOOMS)
    built = furnish(p, r)
    assert built.stats["by_control"] == {rw.BOOMS: 1}
    solid = [m for m in built.meshes if m.name[0].isdigit()]
    assert solid and all(m.name.startswith("1WALL_XING") and not m.renderable for m in solid)
    for m in solid:  # none over the road
        assert (np.abs(m.positions[:, 2]) > HALF + 1.0).all()
    seen = np.concatenate([m.positions for m in built.meshes if m.renderable and m.material != rw.PAINT_MATERIAL])
    over = seen[np.abs(seen[:, 2]) < HALF]
    assert not len(over)  # the boom stands beside the road
    assert seen[:, 1].max() > 5.0


def test_a_give_way_line_is_broken_and_a_gravel_road_has_none():
    p, r = planned(rw.PASSIVE)
    built = furnish(p, r)
    assert built.records[0]["estimated"] and built.stats["estimated"] == 1
    assert {a["line"] for a in built.records[0]["approaches"]} == {"broken"}
    assert furnish(p, r, sealed=False).stats["holding_lines"] == 0


def test_an_unknown_crossing_has_its_crossbuck_alone_and_a_disused_one_nothing():
    p, r = planned(None)
    built = furnish(p, r)
    assert built.stats["posts"] == 2 and built.stats["holding_lines"] == 0
    p, r = planned(rw.LIGHTS, railway="disused")
    built = furnish(p, r)
    assert built.meshes == [] and built.stats["by_control"] == {"disused": 1}
    assert p.masks["L"][495:505].all()  # but no guide post stands on its rails
    p, r = planned(None, railway="light_rail")
    assert furnish(p, r).meshes == []


def test_a_one_way_road_has_a_mast_each_side_for_its_one_approach():
    p, r = planned(rw.LIGHTS, oneway=1)
    built = furnish(p, r, oneway=1)
    (a,) = built.records[0]["approaches"]
    assert a["ahead"] and sorted(np.sign(q["n"]) for q in a["posts"]) == [-1, 1]


def test_nothing_else_stands_between_the_holding_lines_and_posts_move_off_a_mouth():
    p, r = planned(rw.STOP)
    lines = [a.line for a in p.crossings[0]["approaches"]]
    for side in "LR":
        assert p.masks[side][min(lines):max(lines) + 1].all()
        assert not p.masks[side][:300].any()
    blocked = {k: np.zeros(len(r.s), bool) for k in "LR"}
    blocked["L"][485:498] = True
    moved, _ = planned(rw.STOP, blocked=blocked)
    ahead = next(a for a in moved.crossings[0]["approaches"] if a.ahead)
    assert ahead.post == 484
    blocked["L"][460:498] = True
    left_out, _ = planned(rw.STOP, blocked=blocked)
    assert next(a for a in left_out.crossings[0]["approaches"] if a.ahead).post is None


def test_warning_signs_stand_further_out_on_a_faster_road_and_none_past_its_ends():
    for limit, metres in ((50.0, 70.0), (80.0, 142.0), (100.0, 205.0)):
        p, _ = planned(rw.STOP, limit=limit)
        assert [abs(a.warning - 500) for a in p.crossings[0]["approaches"]] == pytest.approx([metres] * 2, abs=1)
    p, _ = planned(rw.STOP, limit=100.0, x=100.0)
    assert [a.warning is None for a in p.crossings[0]["approaches"]] == [True, False]


def test_every_material_has_its_texture_and_the_faces_are_drawn():
    names = {rw.BED, rw.RUST, rw.FLUSH, rw.FLUSH_OLD, *rw.SLEEPER_KINDS.values()}
    assert names <= set(textures.LIBRARY)
    for name, m in rw.materials(names | {rw.MATERIAL, rw.RETRO_MATERIAL, rw.PAINT_MATERIAL}).items():
        assert m.texture in textures.LIBRARY or m.texture == rw.TEXTURE, name
    tex = rw.atlas()
    boxes = [shapely.box(*c) for c in tex.cells.values()]
    assert all(not a.buffer(-1e-6).intersects(b.buffer(-1e-6)) for i, a in enumerate(boxes) for b in boxes[i + 1:])
    assert all(0 <= v <= 1 for c in tex.cells.values() for v in c)


# -- the sources -------------------------------------------------------------------------------------------------------

def test_new_south_wales_table():
    rows = nsw._all()
    assert len(rows) == 1294 and {c for *_, c in rows} == {rw.STOP, rw.GIVE_WAY, rw.LIGHTS, rw.BOOMS}
    (adamstown,) = nsw.records((151.715, -32.938, 151.725, -32.930))
    assert adamstown["control"] == rw.BOOMS
    assert australia(56).level_crossings((151.715, -32.938, 151.725, -32.930), None) == [adamstown]
    assert australia(53).level_crossings is None


def test_western_australia_table():
    rows = wa._all()
    assert len(rows) == 1181 and {c for *_, c in rows} == {rw.STOP, rw.GIVE_WAY, rw.LIGHTS, rw.BOOMS}
    box = (116.7737, -30.7068, 116.7738, -30.7067)  # Northam-Pithara Road
    (pithara,) = wa.records(box)
    assert pithara["control"] == rw.LIGHTS
    for zone in (49, 50, 51, 52):
        assert australia(zone).level_crossings(box, None) == [pithara]
        assert australia(zone).level_crossings_attribution == wa.ATTRIBUTION


def test_tasmanias_layer_is_asked_once_and_leaves_out_pedestrian_crossings(tmp_path, monkeypatch):
    kinds = ["Non-Signalled Level Crossing", "Signalled Level Crossing and Barrier", "Signalled Pedestrian Crossing"]
    asked = []

    class Answer:
        def raise_for_status(self):
            pass

        def json(self):
            return {"features": [{"geometry": {"x": 147.0 + k, "y": -42.0}, "attributes": {"TNODE_FEAT": kind}}
                                 for k, kind in enumerate(kinds)]}

    monkeypatch.setattr(tas, "records", TAS_RECORDS)
    monkeypatch.setattr(tas.httpx, "get", lambda *a, **k: asked.append(k) or Answer())
    settings = config.load().__class__(**{**config.load().__dict__, "cache_dir": tmp_path})
    for _ in range(2):
        got = TASMANIA.level_crossings((146.9, -42.1, 149.1, -41.9), settings)
    assert [g["control"] for g in got] == [rw.PASSIVE, rw.BOOMS] and len(asked) == 1
    monkeypatch.setattr(Answer, "json", lambda self: {"error": {"code": 400}})
    with pytest.raises(tas.ServiceError):
        tas.records((145.0, -42.1, 145.1, -41.9), settings)


def test_the_route_stage_writes_the_line_and_the_crossing_and_credits_the_record(tmp_path, monkeypatch):
    from test_rail_and_paths import _route

    from mapcreator.pipeline import route_stage
    from mapcreator.providers.osm import overpass

    monkeypatch.setattr(overpass, "fetch", lambda query, settings, **kw: {"elements": []})
    monkeypatch.setattr(tas, "records", lambda bbox, settings: [{"lon": 147.31005, "lat": -42.80, "control": rw.LIGHTS}])
    work, out, _ = _route(tmp_path, monkeypatch)
    assert out["railways"] == {"lines": 1, "level_crossings": 1}
    doc = work.read_json(route_stage.STAGE, rw.FILE)
    (c,) = doc["crossings"]
    assert (c["control"], c["control_from"]) == (rw.LIGHTS, "record")
    assert doc["lines"][0][0]["gauge_m"] == 1.067
    assert [a["dataset"] for a in work.read_json(route_stage.STAGE, "attributions.json")] == [tas.ATTRIBUTION.dataset]

    def down(bbox, settings):
        raise tas.ServiceError("down")

    monkeypatch.setattr(tas, "records", down)  # the build goes on: the crossing is there, its control isn't known
    work, _, _ = _route(tmp_path / "again", monkeypatch)
    assert work.read_json(route_stage.STAGE, rw.FILE)["crossings"][0]["control"] == rw.UNKNOWN


def test_the_index_keeps_level_crossings_and_trams():
    assert index.is_road_node({"railway": "level_crossing"}) and not index.is_road_node({"railway": "signal"})
    kept = index.road_node_tags({"railway": "level_crossing", "crossing:barrier": "half", "note": "x"})
    assert kept == {"railway": "level_crossing", "crossing:barrier": "half"}
    assert "tram" in overpass.RAILWAYS.split("|")


def test_the_signs_faces_are_lit_at_night_as_every_other_sign():
    from mapcreator.core import furniture
    from mapcreator.pipeline import track_stage

    face = rw.materials({rw.RETRO_MATERIAL})[rw.RETRO_MATERIAL]
    assert face.night_diffuse == furniture.SIGN_FACE_NIGHT
    assert rw.RETRO_MATERIAL in track_stage.SIGN_FACES
