"""Several joined roads in one track: where they join (`pipeline.joins`, `pipeline.network`), what each keeps of the
country round it (`core.network`), and the joined folder's files (`pipeline.network_track`)."""

import dataclasses
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from mapcreator.core import centreline as cl
from mapcreator.core import kerbs, kn5
from mapcreator.core import network as net
from mapcreator.core import stubs
from mapcreator.core.scene import LocalFrame
from mapcreator.core.section import CROWN
from mapcreator.job import Job, Layouts, Waypoint
from mapcreator.pipeline import beamng_level, joins, network, network_track, route_stage
from mapcreator.pipeline.joins import Joins, Row
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.providers.osm import graph as osm_graph
from mapcreator.regions import job_region

ROW = Row((25.0, 0.4), 101.0, 0.03, 0.02, 3.0, 0.02, 0.03)


def _line(n=300):
    return cl.smooth(np.column_stack([np.linspace(25.0, 25.0 + n, 31), np.zeros(31)]))


# -- joining the road's line, height and section -------------------------------------------------------------------------

def test_a_joined_road_starts_on_the_stubs_last_row_and_eases_into_its_own_line():
    line = _line()
    out = Joins(start=ROW).line(line)
    assert np.allclose(out.xy[0], ROW.xy, atol=1e-9) and out.heading[0] == pytest.approx(ROW.heading)
    assert np.allclose(out.xy[45:], line.xy[45:]) and np.allclose(out.heading[45:], line.heading[45:])
    along = np.arctan2(*np.diff(out.xy, axis=0).T[::-1])
    assert np.abs(along - (out.heading[1:] + out.heading[:-1]) / 2).max() < 1e-3  # it heads the way it runs


def test_a_road_that_finishes_on_another_meets_its_row_looking_the_other_way():
    line = _line()
    end = Row((line.xy[-1][0], -0.5), 101.0, 0.02, -0.01, 3.0, 0.02, 0.03)
    out = Joins(finish=end).line(line)
    assert np.allclose(out.xy[-1], end.xy, atol=1e-9) and out.heading[-1] == pytest.approx(end.heading)
    assert np.allclose(out.xy[:-45], line.xy[:-45])


@pytest.mark.parametrize("end", ["start", "finish"])
def test_height_grade_and_section_meet_the_row_and_leave_the_rest(end):
    s = np.arange(301.0)
    z, grade, vc = 100 + 0.05 * s, np.full(301, 0.05), np.zeros(301)
    j, i = Joins(**{end: ROW}), 0 if end == "start" else -1
    z2, g2, v2 = j.height(s, z, grade, vc)
    assert z2[i] == pytest.approx(ROW.z) and g2[i] == pytest.approx(ROW.grade)
    assert np.abs(np.gradient(z2, s) - g2)[2:-2].max() < 2e-3 and np.abs(np.gradient(g2, s) - v2)[2:-2].max() < 2e-3
    far = slice(70, None) if end == "start" else slice(None, -70)
    assert np.allclose(z2[far], z[far])
    half_l, half_r, slope_l, slope_r = j.across(s, *(np.full(301, v) for v in (4.0, 4.0, 0.05, -0.05)))
    assert (half_l[i], half_r[i], slope_l[i], slope_r[i]) == pytest.approx((3.0, 3.0, 0.02, 0.03))
    assert (half_l[far] == 4.0).all() and (slope_r[far] == -0.05).all()


def _kerbed(k, path=2.5):
    plan = kerbs.none_plan(np.full(301, 3.0), np.full(301, 3.0))
    plan.kerb = {side: np.asarray(k, float) for side in "LR"}
    plan.path = {side: np.where(plan.kerb[side] > 0, path, 0.0) for side in "LR"}
    plan.paved = {side: np.where(plan.kerb[side] > 0, 1.5, 0.0) for side in "LR"}
    return plan


def test_a_stubs_kerb_carries_on_into_the_road_that_joins_it():
    s, row = np.arange(301.0), dataclasses.replace(ROW, kerb=True)
    assert (kerbs.stub_weights(np.arange(17.0), True, runs_on=True) == 1).all()
    assert kerbs.stub_weights(np.arange(17.0), True)[-1] == 0
    town = _kerbed(kerbs.ramp_in(np.ones(301, bool), s, kerbs.KERB_TAPER_M))
    out = Joins(start=row).kerbed(s, town)
    assert (out.kerb["L"][:-3] == 1).all() and out.kerb["L"][-1] == 0  # its other end tapers off as it did
    assert out.path["R"][0] == pytest.approx(2.0 - kerbs.CHANNEL_M) and (out.path["R"][7:-1] == 2.5).all()
    country = Joins(finish=row).kerbed(s, _kerbed(np.zeros(301)))
    assert country.kerb["R"][-1] == 1 and not country.kerb["R"][:-3].any() and not country.paved["R"].any()
    plain = Joins(start=ROW).kerbed(s, town)
    assert all((getattr(plain, a)[side] == getattr(town, a)[side]).all() for a in ("kerb", "path", "paved") for side in "LR")


def test_a_row_turned_round_swaps_its_sides():
    t = ROW.turned()
    assert (t.grade, t.slope_left, t.slope_right) == (-0.02, 0.03, 0.02) and t.turned().grade == ROW.grade


def test_the_route_is_cut_to_where_the_other_roads_junction_ends():
    route = osm_graph.Route(np.array([[0.0, 0], [20, 0], [40, 0], [500, 0]]), np.array([0, 1, 2]), [{}, {}, {}], 0.0)
    out = Joins(start=ROW).trimmed(route)
    assert np.allclose(out.xy, [[25.0, 0.4], [40, 0], [500, 0]]) and out.seg_way.tolist() == [1, 2]
    back = Joins(finish=ROW).trimmed(osm_graph.Route(route.xy[::-1], route.seg_way[::-1], route.ways, 0.0))
    assert np.allclose(back.xy, out.xy[::-1]) and back.seg_way.tolist() == [2, 1]
    with pytest.raises(joins.JoinError, match="30.0 m from"):
        Joins(start=Row((25.0, 30.0), *list(vars(ROW).values())[1:])).trimmed(route)


def test_joins_are_read_back_as_written_and_a_single_road_has_none(tmp_path):
    work = WorkDir(tmp_path / "a")
    assert joins.load(work) is None and joins.load(None) is None
    j = Joins(((5, 6, "left"),), ROW, None, LocalFrame(1.0, 2.0, 3.0), ((1.0, 2.0),), (25.0,))
    j.write(work)
    assert joins.load(work) == j and j.joined_ends == (True, False)


def test_an_open_side_road_is_cut_short_and_isnt_closed():
    j = {"node": 5, "way_id": 6, "side": "left", "line": [[0, 0], [0, 100]]}
    other = {**j, "side": "right"}
    out = Joins(open_arms=((5, 6, "left"),), stub_m=(25.0,)).shortened([j, other])
    assert out[0]["open"] and out[0]["line"] == [[0, 0], [0, 25]] and out[1] is other
    assert out[0]["beyond"] == [[0, 25], [0, 100]] and np.allclose(stubs._ahead(out[0])[[0, -1]], [[0, 26], [0, 40]])
    assert not len(stubs._ahead(j))
    assert joins.closed(out) == [other]


def test_an_open_stub_has_a_row_every_metre():
    st = {"ribbon_from_m": 9.0, "rows": {"d": list(range(41))}}
    assert np.diff(stubs._ribbon_rows(st)).max() == 2 and (np.diff(stubs._ribbon_rows({**st, "open": True})) == 1).all()


def test_an_open_stub_is_itself_by_its_end_beside_a_bend_that_follows_it_round():
    turn = np.linspace(0, math.pi / 2, 20)[1:]
    bend = np.column_stack([300 + 12 * np.sin(turn), 12 - 12 * np.cos(turn)])
    line = cl.smooth(np.vstack([[[0.0, 0], [150, 0], [300, 0]], bend, [[312.0, 100], [312, 200]]]))
    n = len(line.s)
    c = {"s": line.s, "xy": line.xy, "heading": line.heading, "curvature": line.curvature, "z": np.full(n, 10.0),
         "grade": np.zeros(n)}
    across = {f"half_{side}": np.full(n, 3.2) for side in ("left", "right")}
    across |= {"slope_left": np.full(n, 0.1), "slope_right": np.full(n, -0.1)}
    j = {"id": 0, "at_m": 299.0, "xy": [299.0, 0.0], "side": "left", "line": [[299.0, 0], [299, 38]], "length_m": 38.0,
         "width_m": 5.8, "highway": "residential"}

    def lean(**kw):
        st, = stubs.plan([{**j, **kw}], c, across, lambda x, y: np.full(np.shape(x), 10.0))["stubs"]
        r, half = st["rows"], st["rows"]["half_m"][-1]
        return (r["z"][-1] - r["z_left"][-1]) / half, (r["z"][-1] - r["z_right"][-1]) / half

    assert lean(open=True) == pytest.approx((CROWN, CROWN), abs=2e-3)
    assert max(np.abs(np.array(lean()) - CROWN)) > 0.01


def test_an_open_stubs_mouth_has_no_fold():
    def z(p):  # the road falls, the stub climbs away from it
        return -0.06 * p[..., 0] + 0.004 * np.maximum(p[..., 1] - 3, 0) ** 2

    def ribbon(origin, along, left, n):
        p = np.asarray(origin, float) + np.arange(n)[:, None, None] * along + np.linspace(3, -3, 5)[None, :, None] * left
        return SimpleNamespace(e=p[..., 0], n=p[..., 1], h=z(p), road_cols=slice(0, 5))

    road = ribbon((-20.0, 0.0), np.array([1.0, 0]), np.array([0.0, 1]), 41)
    stub = ribbon((0.0, 15.0), np.array([0.0, 1]), np.array([-1.0, 0]), 10)
    edge = np.column_stack([np.arange(-9.0, 10), np.full(19, 3.0)])
    side = np.array([[9.0 - 6 * math.sin(a), 15 - 12 * math.cos(a)] for a in np.linspace(0, math.pi / 2, 14)])
    ring = np.vstack([edge, side[1:], np.column_stack([stub.e[0], stub.n[0]])[1:-1][::-1], (side * [-1, 1])[::-1][:-1]])
    own = np.column_stack([np.zeros(10), np.arange(4.0, 14)])
    off = z(own) + np.where(own[:, 1] < 12, 0.3, 0.0)  # its own cross-section stands proud of the corners
    pts, h = stubs._through(ring, z(ring), own, off, road, stub, 11, 29, 0)
    assert np.allclose(pts[:10], own) and shapely.contains_xy(shapely.Polygon(ring), *pts.T).all() and len(pts) > 60
    assert np.abs(h - z(pts)).max() < 0.05 and h[9] == pytest.approx(off[9])
    flat, level = stubs._through(ring, ring @ [0.1, 0.2], own, own @ [0.1, 0.2], *(
        SimpleNamespace(e=r.e, n=r.n, h=0.1 * r.e + 0.2 * r.n, road_cols=r.road_cols) for r in (road, stub)), 11, 29, 0)
    assert np.allclose(level, flat @ [0.1, 0.2])


def test_an_open_stubs_mouth_keeps_its_points_where_the_triangles_lose_an_edge(monkeypatch):
    # A mouth's long thin corner can lose an edge to the points across it, and a closed stub's is then drawn without its
    # points inside: big flat triangles, with a jolt where they end.
    t = np.linspace(0, 2 * math.pi, 40, endpoint=False)
    ring = np.column_stack([30 * np.cos(t), 9 * np.sin(t) * (1 + 0.5 * np.cos(t))]) + [522000.0, 5249000.0]
    e, n = np.meshgrid(np.arange(-28.0, 29), np.arange(-12.0, 13))
    inner = np.column_stack([e.ravel(), n.ravel()]) + [522000.0, 5249000.0]
    poly = shapely.Polygon(ring)
    inner = inner[shapely.contains_xy(poly.buffer(-0.9), *inner.T)]
    pts = np.vstack([ring, inner])

    def corners(tri):
        return {frozenset(q) for q in tri.tolist()}

    def longest(tri):
        return np.hypot(*(pts[tri] - pts[np.roll(tri, 1, axis=1)]).reshape(-1, 2).T).max()

    whole = stubs._triangulate(ring, inner)
    monkeypatch.setattr(stubs, "Delaunay", lambda p: SimpleNamespace(simplices=np.array([[0, 1, 2]])))
    assert stubs._triangulate(ring, inner).max() < len(ring)
    kept = stubs._triangulate(ring, inner, keep=True)
    assert set(kept.ravel().tolist()) == set(range(len(pts))) and len(corners(kept)) == len(kept) == len(whole)
    assert longest(kept) == pytest.approx(longest(whole)) and longest(kept) < 5


def test_an_open_stub_eases_onto_a_steep_street():
    # Hillborough Road at Cascade Road: 1 in 5 from the edge of a level road, 0.8 g at 44 km/h as it was first drawn.
    grade = np.interp(np.arange(30), [0, 8, 20, 26], [0.02, 0.22, 0.22, 0.18])
    z = 90 + np.concatenate([[0], np.cumsum(grade)])
    e = stubs._eased(z)
    assert np.abs(np.diff(z, 2)).max() > 0.024 and np.abs(np.diff(e, 2)).max() < 0.016
    assert e[:2] == pytest.approx(z[:2]) and np.abs(np.diff(e, 2)[-stubs.OPEN_HOLD_M:]).max() < 0.004  # no crest
    assert abs(e[-1] - z[-1]) <= stubs.OPEN_SHIFT_M + 1e-6 and np.diff(e).max() <= np.diff(z).max() + 1e-9
    gentle = 90 + 0.004 * np.arange(30.0) ** 2
    assert stubs._eased(gentle) is gentle


def test_an_open_stubs_mouth_doesn_t_double_back_along_the_road(monkeypatch):
    """A wide corner's flare can leave the road's edge by millimetres in its first metre, inside the edge's last step."""
    import tests.test_stubs as ts

    def spiked(plan):
        for st in plan:
            points = st["flares"]["downstream"]["points"]
            a, b = np.array(points[0]), np.array(points[1])
            row = st["flares"]["downstream"]["mainline_row"]
            back = np.array([c["xy"][row - 1][0] - c["xy"][row][0], c["xy"][row - 1][1] - c["xy"][row][1], 0.0])
            points.insert(1, (a + 0.78 * back / np.hypot(*back[:2])).tolist())
            assert np.hypot(*(a - b)[:2]) > 0.1
        return plan

    c, sec, plan, rb, _ = ts.built([ts.junction(300.0, 90.0, jid=0)], dem_h=ts.GROUND - 0.4)
    legs = {}
    for is_open in (False, True):
        st = json.loads(json.dumps(plan))
        st[0]["open"] = is_open
        legs[is_open] = stubs._leg(spiked(st)[0], rb, ts.flat(ts.GROUND - 0.4), True, np.zeros((0, 2)))
    closed, drawn = legs[False].flares["downstream"][2], legs[True].flares["downstream"][2]
    assert len(closed) - len(drawn) == 1 and shapely.Polygon(legs[True].ring).is_valid
    whole = stubs._triangulate(legs[True].ring, legs[True].inner, keep=True)
    assert whole.max() == len(legs[True].ring) + len(legs[True].inner) - 1


# -- finding the joints --------------------------------------------------------------------------------------------------

def _junction(node, xy, towards, side="left"):
    return {"id": 0, "node": node, "way_id": node * 10, "side": side, "name": f"road {node}", "xy": list(xy),
            "line": [list(xy), list(towards)]}


def test_a_roads_ends_are_matched_to_the_side_roads_they_run_along():
    main = np.array([[0.0, 0], [500, 0]])
    side = np.array([[100.0, 0], [100, 300], [400, 300], [400, 0]])
    found = network.find_joints([main, side], [[
        _junction(1, (100, 0), (100, -100), "right"), _junction(1, (100, 0), (100, 100)), _junction(2, (400, 0), (400, 100))
    ], []])
    assert [(j.end, j.other, j.arm) for j in found] == [("start", 0, (1, 10, "left")), ("finish", 0, (2, 20, "left"))]
    with pytest.raises(joins.JoinError, match="road 2 doesn't start or finish"):
        network.find_joints([main, side + [0, 5]], [[_junction(1, (100, 0), (100, 100))], []])


def _street_job(*xy):
    region = job_region([Waypoint(lon=147.33, lat=-42.80)])
    origin = np.array(region.to_xy().transform(147.33, -42.80))
    lon, lat = region.to_lonlat().transform(*(origin + np.asarray(xy, float)).T)
    return Job(track_id="side", waypoints=[Waypoint(lon=a, lat=b) for a, b in zip(lon, lat)]), origin


@pytest.mark.parametrize("drawn", [[(-200, 0), (-90, 0), (0, 0), (0, 300), (0, 600)], [(0, 40), (0, 300), (0, 600)]])
@pytest.mark.parametrize("turned", [False, True])
def test_a_road_drawn_from_near_a_junction_is_moved_onto_it(drawn, turned):
    drawn = drawn[::-1] if turned else drawn
    job, origin = _street_job(*drawn)
    main, j = np.array([(-500.0, 0.0), (500.0, 0.0)]) + origin, _junction(7, origin, origin + (0, 100))
    out = network.joined_job(job, np.array(drawn, float) + origin, [main], [j])
    to_xy = job_region(job.waypoints).to_xy()
    at = [np.subtract(to_xy.transform(w.lon, w.lat), origin) for w in (out.waypoints[::-1] if turned else out.waypoints)]
    assert np.allclose(at, [(0, 0), (0, 300), (0, 600)], atol=0.1)  # what lay along the first road, or short of it, is gone
    there, _ = _street_job((0, 0), (0, 600))
    assert network.joined_job(there, np.array([(0, 0), (0, 600.0)]) + origin, [main], [j]) is there  # already on it


def test_roads_may_only_meet_where_they_join():
    main, over = np.array([(-500.0, 0.0), (500.0, 0.0)]), np.array([(0.0, -300.0), (0.0, 300.0)])
    with pytest.raises(joins.JoinError, match="Road 2 crosses or runs along Road 1 away") as e:
        network.check_apart([main, over], [], ["Road 1", "Road 2"])
    assert e.value.kind == "crosses_joined" and np.allclose(e.value.xy, (0, 0), atol=5)
    with pytest.raises(joins.JoinError, match="Road 2's finish is on Road 1") as e:
        network.check_apart([main, np.array([(0.0, 300.0), (0.0, 0.0)])], [], ["Road 1", "Road 2"])
    assert e.value.kind == "join_blocked"


@pytest.mark.parametrize("ends, says", [
    (2, "Road 3 (Lenah Street) is too short: it's 152 m long, the junctions it's joined at take 59 m of that, and at least "
        "130 m has to be left for its start and finish lines. Make it 190 m or longer"),
    (1, "Road 3 (Lenah Street) is too short: it's 152 m long, the junction it's joined at takes 59 m of that, and at least "
        "130 m has to be left for its start and finish lines. Make it 190 m or longer"),
    (0, "Road 3 (Lenah Street) is too short: it's 93 m long, and a track needs at least 130 m of road for its start and "
        "finish lines. Make it 190 m or longer"),
])
def test_a_road_too_short_between_its_junctions_is_named_and_marked(ends, says):
    # It said "The route is 93 m long", a length nobody had drawn, not of which road, and marked nothing.
    line = np.array([(0.0, 0.0), (0.0, 152.0)])
    e = network._too_short("Road 3 (Lenah Street)", line, route_stage.too_short(93.0), ends)
    assert str(e) == says and e.kind == "joined_too_short" and e.xy == (0.0, 76.0)


def test_what_a_network_may_have():
    road = {"waypoints": [{"lon": 147.1, "lat": -42.9}, {"lon": 147.11, "lat": -42.9}]}

    def make(*roads):
        return network.Network.model_validate({"track_id": "net", "roads": [{**road, **r} for r in roads]})

    assert [j.layouts.value for j in make({"track_id": "a"}, {"track_id": "b"}).road_jobs()] == ["forward"] * 2
    for bad in (({"track_id": "a"},), ({"track_id": "a"}, {"track_id": "a"}),
                ({"track_id": "a"}, {"track_id": "abcdefghijkl"}), ({"track_id": "a"}, {"track_id": "b", "follow_road": True})):
        with pytest.raises(ValueError):
            make(*bad)


# -- sharing out the country ---------------------------------------------------------------------------------------------

def _ground(name, height, lo=(-200, -200), hi=(200, 200), step=10.0):
    x, z = np.meshgrid(np.arange(lo[0], hi[0] + 1, step), np.arange(lo[1], hi[1] + 1, step), indexing="ij")
    n, m = x.shape
    i = (np.arange(n - 1)[:, None] * m + np.arange(m - 1)).ravel()
    tri = np.vstack([np.column_stack([i, i + 1, i + m]), np.column_stack([i + 1, i + m + 1, i + m])])
    pos = np.column_stack([x.ravel(), np.broadcast_to(height(x, z), x.shape).ravel(), z.ravel()])
    extra = np.tile([0, 1.0, 0, 0, 0, 1, 0, 0], (len(pos), 1))
    return net.Piece(name, "terrain", pos, extra, tri)


def _box(name, x, z, size=8.0):
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * size / 2 + [x, z]
    pos = np.vstack([np.column_stack([corners[:, 0], np.full(4, y), corners[:, 1]]) for y in (0.0, 3.0)])
    tri = np.array([[a, (a + 1) % 4, a + 4] for a in range(4)] + [[(a + 1) % 4, (a + 1) % 4 + 4, a + 4] for a in range(4)])
    return net.Piece(name, "brick", pos, np.zeros((8, 8)), tri)


ALONG = np.column_stack([np.linspace(-200, 200, 401), np.zeros(401)])  # a road along x, with a stub up to z = 25
UP = np.column_stack([np.zeros(176), np.linspace(25, 200, 176)])
STUB = np.column_stack([np.zeros(26), np.linspace(0, 25, 26)])


@pytest.fixture
def lands():
    return net.territories([net.Road(ALONG, 3.0, [STUB]), net.Road(UP, 3.0)], (-250, -250, 250, 250))


def test_the_country_is_shared_out_with_no_gap_and_the_line_runs_across_the_road_at_the_joint(lands):
    a, b = lands
    assert shapely.area(a) + shapely.area(b) == pytest.approx(500 * 500, rel=1e-9)
    assert shapely.area(shapely.intersection(a, b)) == pytest.approx(0, abs=1e-6)
    line = net.border(b, [a])
    across = shapely.linestrings([[-5, 25], [5, 25]])
    assert shapely.hausdorff_distance(shapely.intersection(line, shapely.box(-5, 20, 5, 30)), across) < 0.05
    assert b.contains(shapely.Point(3, 100)) and a.contains(shapely.Point(3, 10)) and a.contains(shapely.Point(150, 60))


def test_ground_is_cut_along_the_line_and_the_two_halves_make_the_whole(lands):
    line = net.border(lands[0], [lands[1]])
    g = _ground("1GRASS_T000", lambda x, z: 0.1 * x)
    got = []
    for land in lands:
        p, mine = net.cut(g, net.Country(land, line, [[0, 25]]))
        assert np.allclose(p.pos[:, 1], 0.1 * p.pos[:, 0], atol=1e-6)
        assert np.allclose(np.linalg.norm(p.extra[:, :3], axis=1), 1.0)
        p = p.only(mine)
        got.append(shapely.area(shapely.polygons(p.xz[p.tri])).sum())
    assert sum(got) == pytest.approx(400 * 400, rel=1e-6) and min(got) > 10000


def test_a_corner_a_few_millimetres_over_the_line_is_the_other_roads():
    # Two streets of Adelaide's (30 Dec 2026): the ground of one ended 7 mm over the line and the other's began at it. The
    # corner was left on the triangle it belonged to, which was the first road's, and the hole failed the whole build.
    pos = np.array([[0.008, 1.0, 0.0], [-10.0, 1.0, -10.0], [-10.0, 1.0, 10.0]])
    corner = net.Piece("1GRASS_T000", "m", pos, np.tile([0, 1.0, 0, 0, 0, 1, 0, 0], (3, 1)), np.array([[0, 1, 2]]))
    line = shapely.LineString([(0, -50), (0, 50)])
    for land, area in ((shapely.box(-50, -50, 0, 50), 100.08), (shapely.box(0, -50, 50, 50), 0.008 ** 2)):
        p, mine = net.cut(corner, net.Country(land, line, []))
        assert mine.any() and shapely.area(shapely.polygons(p.xz[p.tri[mine]])).sum() == pytest.approx(area, rel=1e-3)


def test_a_later_roads_ground_meets_the_earlier_ones_and_stays_put_at_its_own_road(lands):
    line = net.border(lands[1], [lands[0]])
    country = net.Country(lands[1], line, [[0, 25]])
    first, second = _ground("1GRASS_T000", lambda x, z: 2.0 + 0 * x), _ground("1GRASS_T000", lambda x, z: 1.5 + 0.001 * z)
    p, mine = net.cut(second, country)
    near = shapely.buffer(line, 2.0)
    moved = net.Settled(net.Road(UP, 3.0), line, net.Heights([p], near), net.Heights([first], near))
    up = moved(p.xz)
    on = shapely.distance(line, shapely.points(p.xz)) < 0.01
    to_road = shapely.distance(shapely.linestrings(UP), shapely.points(p.xz))
    assert on.sum() > 20 and np.allclose((p.pos[:, 1] + up)[on & (to_road > 6)], 2.0, atol=1e-4)
    assert (up[to_road < 4] == 0).all() and up.max() < 0.51 and up.min() >= 0
    assert (up[shapely.distance(line, shapely.points(p.xz)) > net.FADE_M] == 0).all()
    hem = net.hems(p.only(mine), country)
    assert hem.pos[:, 1].min() < 1.0 and (shapely.distance(line, shapely.points(hem.xz)) < 0.03).all()


def test_no_sliver_of_ground_is_left_across_the_road_at_a_joint():
    def strip(name, x0, x1, z0, z1):
        pos = np.array([[x0, 1.0, z0], [x1, 1.0, z0], [x1, 1.0, z1], [x0, 1.0, z1]])
        return net.Piece(name, "m", pos, np.zeros((4, 8)), np.array([[0, 2, 1], [0, 3, 2]]))

    road = net.paved([strip("1ROAD_000", -3, 3, 0, 10), strip("1ROAD_J000", -3, 3, -10, 0), strip("1GRASS_V", 3, 5, 0, 10)],
                     np.array([[0.0, 0.0]]))
    assert net.under(strip("1GRASS_T000", -3, 3, -0.01, 0.0), road)[1].all()
    assert not net.under(strip("1GRASS_T001", 4, 40, -0.01, 0.0), road)[1].any()
    assert not net.under(strip("1GRASS_T001", 3, 40, -0.01, 0.0), road)[1].any()  # up to its edge
    assert not net.under(strip("1ROAD_001", -3, 3, 0, 1), road)[1].any()
    assert not net.under(strip("1GRASS_T000", -3, 3, -0.01, 0.0), net.paved([], np.zeros((0, 2))))[1].any()
    # One that reaches out from under the road keeps the part beside it: mostly under it, it was left out whole, and that
    # left a hole at the corner where the later road begins.
    p, hidden = net.under(strip("1GRASS_T002", 1.0, 3.04, -0.05, 0.05), road)
    kept = shapely.union_all(shapely.polygons(p.xz[p.tri[~hidden]]))
    assert kept.symmetric_difference(shapely.box(3.0, -0.05, 3.04, 0.05)).area < 1e-6 and np.allclose(p.pos[:, 1], 1.0)


def test_a_kerb_and_the_grass_behind_it_both_end_on_the_joints_row():
    # Out at the kerb the border can run a few centimetres short of the row the later road starts at. Its grass was cut
    # there and its kerb wasn't, and the kerb's corner with no grass beside it failed the build (Jan 2027).
    def strip(name, x0, x1):
        pos = np.array([[x, 1.0, z] for z in (0.0, 1.0) for x in (x0, x1)])
        return net.Piece(name, "m", pos, np.zeros((4, 8)), np.array([[0, 2, 1], [1, 2, 3]]))

    kerb, grass, ground = strip("1ROAD_KB000", 3.0, 3.6), strip("1GRASS_K000ST", 3.6, 6.0), strip("1GRASS_T000ST", 6.0, 9.0)
    land = shapely.Polygon([(-50, -0.5), (50, 0.5), (50, 50), (-50, 50)])  # from 3 cm past the row at the kerb
    country = net.Country(land, shapely.LineString([(-50, -0.5), (50, 0.5)]), [[0.0, 0.0]])
    kept = [p.only(mine) for p, mine in (net.cut(p, country) for p in (kerb, grass, ground))]
    corners = {tuple(q) for q in kept[1].pos.round(6)}
    assert all(tuple(q) in corners for q in kept[0].pos.round(6) if q[0] == 3.6)
    assert kept[2].xz[:, 1].min() > 0.05  # the ground beside them is still cut along the line
    far = net.Country(land, country.line, [[40.0, 0.0]])
    assert net.cut(grass, far)[0].pos.shape[0] > 4  # and so is a kerb's grass anywhere else


def test_a_house_goes_whole_to_one_road(lands):
    line = net.border(lands[0], [lands[1]])
    x = next(x for x in np.arange(20, 100, 0.5) if lands[0].contains(shapely.Point(x, 60)) and x > 40)
    house = [_box("BUILDING_WALL", x, 60), _box("BUILDING_ROOF", x + 1.5, 60, 11.0)]
    kept = [network_track._standing(house, net.Country(land, line, [[0, 25]]), None) for land in lands]
    assert sorted(len(k) for k in kept) == [0, 2] and all(len(p.tri) == 8 for k in kept for p in k)


def test_an_end_wall_stops_where_another_roads_country_starts(lands):
    line = net.border(lands[0], [lands[1]])
    x = np.arange(-70.0, 71.0, 2.0)  # a wall that closes a road's end, across the later road
    pos = np.vstack([np.column_stack([x, np.full(len(x), y), np.full(len(x), 60.0)]) for y in (0.0, 4.0)])
    i = np.arange(len(x) - 1)
    tri = np.vstack([np.column_stack([i, i + 1, i + len(x)]), np.column_stack([i + 1, i + 1 + len(x), i + len(x)])])
    wall = net.Piece("1WALL_END_FINISH", "wall", pos, np.zeros((len(pos), 8)), tri)
    kept = network_track._standing([wall], net.Country(lands[0], line, [[0, 25]]), None)
    at = kept[0].xz[kept[0].tri].mean(axis=1)
    assert 0 < len(at) < len(tri) and all(lands[0].buffer(0.01).contains(shapely.Point(q)) for q in at)


# -- the joined folder ---------------------------------------------------------------------------------------------------

def _material(name, texture="t.dds"):
    return {"name": name, "shader": "ksPerPixel", "blend": 0, "alpha_tested": 0, "depth": 0,
            "properties": {"ksAmbient": (0.4,) + (0.4,) * 9}, "textures": {"txDiffuse": texture}}


def test_materials_alike_are_one_and_others_get_the_roads_name():
    m = network_track.Materials()
    assert m.add(_material("grass"), {"t.dds": b"1"}, "a", "") == "grass"
    assert m.add(_material("grass"), {"t.dds": b"1"}, "b", "") == "grass"
    assert m.add(_material("grass"), {"t.dds": b"2"}, "b", "") == "grass_b"
    assert m.add(_material("grass"), {"t.dds": b"1"}, "c", "a script of its own") == "grass_c"
    assert set(m.textures) == {"t.dds", "t_b.dds"} and m.materials["grass_b"].textures == {"txDiffuse": "t_b.dds"}


def test_a_materials_properties_come_through_a_kn5_unchanged(tmp_path):
    mat = kn5.Kn5Material("a", properties={"x": 0.4, "colour": (1.0, 2.0, 3.0)}, textures={"txDiffuse": "t.dds"})
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1.0]])
    mesh = kn5.Kn5Mesh("m", 0, pos, np.tile([0, 1.0, 0], (3, 1)), pos[:, [0, 2]], np.array([[0, 2, 1]]))
    kn5.write(tmp_path / "a.kn5", root="a", textures={"t.dds": b"1"}, materials=[mat], meshes=[mesh], dummies=[])
    first = kn5.read(tmp_path / "a.kn5")
    m = network_track.Materials()
    m.add(first["materials"][0], first["textures"], "a", "")
    m.write(tmp_path / "b.kn5", network_track._pieces(first, {"a": "a"}), [])
    again = kn5.read(tmp_path / "b.kn5")
    assert again["materials"] == first["materials"]
    assert (again["nodes"][1]["vertices"] == first["nodes"][1]["vertices"]).all()


CONFIG_A = """[INCLUDE: common/conditions.ini]

[MATERIAL_ADJUSTMENT_0]
MATERIALS=sign
KEY_0=ksDiffuse

[GRASS_FX]
GRASS_MATERIALS=grass

[TREES]
LIST_0=trees/trees.txt
SURFACE_MATERIALS=grass
SEASON_AUTUMN_0=MC_AUTUMN
SEASON_AUTUMN_1=euc.bin, 0

[SCRIPT_...]
SCRIPT=snow.lua
"""


def test_the_roads_configs_become_one():
    config_b = CONFIG_A.replace("euc.bin", "pine.bin").replace("sign", "sign, board") + "\n[MATERIAL_ADJUSTMENT_1]\nMATERIALS=gone\nKEY_0=x\n"

    class B:
        def __init__(self, key, names):
            self.key, self.material_names, self.node_names = key, names, {}

    out = dict(network_track._merged_config(
        [(network_track._sections(CONFIG_A), B("a", {})), (network_track._sections(config_b), B("b", {"grass": "grass_b"}))],
        {"sign", "board", "grass", "grass_b"}))
    assert list(out) == ["[INCLUDE: common/conditions.ini]", "[MATERIAL_ADJUSTMENT_0]", "[GRASS_FX]", "[TREES]",
                         "[SCRIPT_...]"]
    assert dict(out["[MATERIAL_ADJUSTMENT_0]"])["MATERIALS"] == "sign, board"
    assert dict(out["[GRASS_FX]"])["GRASS_MATERIALS"] == "grass, grass_b"
    trees = dict(out["[TREES]"])
    assert (trees["LIST_0"], trees["LIST_1"]) == ("trees/a.txt", "trees/b.txt")
    assert [trees[f"SEASON_AUTUMN_{k}"] for k in range(3)] == ["MC_AUTUMN", "euc.bin, 0", "pine.bin, 0"]


def test_trees_keep_to_their_roads_country(lands):
    class B:
        country, moved = net.Country(lands[0], net.border(lands[0], [lands[1]]), []), None

    text = "configure: size variance = 1, 1\ntree: a.bin; pos=100.00, 5.00, 10.00; angle = 1; size = 1\n" \
           "tree: a.bin; pos=2.00, 5.00, 100.00; angle = 1; size = 1\n"
    assert network_track._trees(text, B) == "\n".join(text.splitlines()[:2]) + "\n"


def test_every_source_is_credited_once(tmp_path):
    class B:
        def __init__(self, title, text):
            self.title, self.folder = title, tmp_path / title
            self.folder.mkdir()
            (self.folder / "ATTRIBUTION.txt").write_text(text)

    base = "{}: track.\n\nData sources:\n- one: CC BY\n{}\nroad_guide.json holds x,\nand y.\nChanges: some.\n\nThe end.\n"
    text = network_track._attribution([B("A", base.format("A", "- two: CC BY")),
                                       B("B", base.format("B", "- three: ODbL") + "\nOnly here.\n")], "A and B")
    assert [text.count(x) for x in ("- one", "- two", "- three", "The end.", "Changes", "Only here.")] == [1] * 6
    assert "road_guide" not in text and "For B:\n\nOnly here." in text


def test_job_folders_are_the_networks_own(tmp_path):
    class S:
        work_dir = tmp_path

    road = {"waypoints": [{"lon": 147.1, "lat": -42.9}, {"lon": 147.11, "lat": -42.9}]}
    n = network.Network(track_id="net", roads=[Job(track_id=k, **road) for k in ("a", "b")])
    path = tmp_path / "net.json"
    path.write_text(json.dumps(n.model_dump(mode="json")))
    assert [r.work.root for r in network.roads_of(network.load_network(path), S)] == [tmp_path / "net/roads" / k for k in "ab"]
    assert math.isclose(network.AT_JUNCTION_M, 1.0)


@pytest.mark.parametrize("beamng", [False, True])
def test_a_game_with_every_road_open_gets_each_of_them_both_ways(tmp_path, monkeypatch, beamng):
    ran = []
    for name in ("plan_roads", "check_built"):
        monkeypatch.setattr(network, name, lambda *a, **k: [])
    monkeypatch.setattr(network, "run_stages", lambda *a, **k: {"validate": {}})
    monkeypatch.setattr(network_track, "join", lambda *a: ran.append("joined") or {})
    monkeypatch.setattr(network_track, "check", lambda *a: ran.append("checked") or [])
    monkeypatch.setattr(network.track_stage, "run", lambda job, settings, work: ran.append((work.root.name, job.layouts)))
    monkeypatch.setattr(beamng_level, "run", lambda job, settings, work, roads: ran.append([job.track_id, len(roads)]))
    road = {"waypoints": [{"lon": 147.1, "lat": -42.9}, {"lon": 147.11, "lat": -42.9}], "beamng": beamng}
    network.run(network.Network(track_id="net", roads=[Job(track_id=k, **road) for k in ("a", "b")]), SimpleNamespace(work_dir=tmp_path))
    # The joined track is made, and checked, from each road driven one way.
    assert ran == ["joined", "checked"] + beamng * [("a", Layouts.BOTH), ("b", Layouts.BOTH), ["net", 2]]
