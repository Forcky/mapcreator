"""Side-road stubs: the plan (where a stub starts, its width, look and heights, its flares sized by the angle, the
mouth, overlaps and timing gates), the meshes (the stub's ribbon, the throat joined to the road's edge and the stub's
first row without a crack, the flares' verges, the road's verge cut and its edge line broken across the mouth), the
terrain fitted round them, clusters (side roads whose mouths overlap drawn as one patch), the placement functions,
validation, and `junctions: none`."""

import json
import math

import numpy as np
import pytest
import shapely

from mapcreator import config
from mapcreator.core import ai_line, junctions, mesh, section, stubs, textures, validate
from mapcreator.core import centreline as cl
from mapcreator.core.layout import RoadModel
from mapcreator.core.scene import LocalFrame
from mapcreator.job import Job
from mapcreator.pipeline import route_stage, section_stage
from mapcreator.pipeline.workdir import WorkDir

FRAME = LocalFrame(0.0, 0.0, 0.0)
HALF = 3.2
CROWN = section.CROWN
GROUND = 10.0


def road(n=1001, z=GROUND, unsealed=False):
    """A straight road east along y = 0, a station every metre, level at `z`, 6.4 m wide with a crown."""
    s = np.arange(n, dtype=float)
    c = {"s": s, "xy": np.column_stack([s, np.zeros(n)]), "heading": np.zeros(n), "curvature": np.zeros(n),
         "z": np.full(n, z, float), "grade": np.zeros(n)}
    sec = {"half_left": np.full(n, HALF), "half_right": np.full(n, HALF), "slope_left": np.full(n, CROWN),
           "slope_right": np.full(n, CROWN), "style": np.full(n, 2 if unsealed else 0, np.int8)}
    return c, sec


def junction(x, deg, *, jid=0, length=100.0, tags=None, highway="residential", closure="minor"):
    a = np.radians(deg)
    line = [[x + d * np.cos(a), d * np.sin(a)] for d in np.linspace(0, length, 21)]
    return {"id": jid, "at_m": x, "xy": [x, 0.0], "side": "left" if deg > 0 else "right", "angle_deg": deg,
            "line": line, "length_m": length, "ends": "length", "highway": highway, "closure": closure,
            "name": f"Side Road {jid}", "tags": {"highway": highway, **(tags or {})}, "width_m": 5.8}


def flat(h=GROUND):
    return lambda x, y: np.full(np.shape(x), h, float)


def plan_one(j, c=None, sec=None, dem=None, **kw):
    if c is None:
        c, sec = road()
    p = stubs.plan([j], c, sec, dem or flat(), **kw)
    return p, (p["stubs"][0] if p["stubs"] else None)


# -- the plan ----------------------------------------------------------------------------------------------------------

def test_a_square_stub_starts_at_the_road_s_edge_with_a_flare_of_8_m_either_side():
    p, st = plan_one(junction(300.0, 90.0))
    rows = st["rows"]
    # d = 0 is where its centreline crosses the road's edge, and its rows run a metre apart out to the end.
    assert rows["xy"][0] == pytest.approx([300.0, HALF], abs=0.05)
    assert rows["d"][:3] == [0, 1, 2] and st["length_m"] == pytest.approx(100.0 - HALF, abs=2.0)
    assert (st["side"], st["surface"], st["style"], st["width_m"]) == ("left", "sealed", "road", 5.8)
    for name in ("upstream", "downstream"):
        f = st["flares"][name]
        # Tangent points fall on the road's rows, a metre apart, so the corner can be a little larger than 8 m.
        assert f["radius_m"] == pytest.approx(stubs.FLARE_RADIUS_M, abs=1.0)
        assert f["tangent_m"] == pytest.approx(f["radius_m"], abs=0.05)  # a square corner: tangent = radius
        assert f["angle_deg"] == pytest.approx(90.0, abs=0.5)
    # The mouth: the road's rows between the flares' tangent points, the side road's width plus 8 m either side.
    a, b = st["mouth"]["rows"]
    assert a == pytest.approx(300 - 2.9 - 8, abs=1.0) and b == pytest.approx(300 + 2.9 + 8, abs=1.0)
    assert st["ribbon_from_m"] == pytest.approx(8.0, abs=1.0)
    # Each flare runs from the road's edge to the stub's, beyond the road everywhere.
    for f in st["flares"].values():
        pts = np.asarray(f["points"])
        assert pts[0, 1] == pytest.approx(HALF) and (pts[:, 1] >= HALF - 1e-6).all()
        assert np.hypot(*np.diff(pts[:, :2], axis=0).T).max() <= stubs.FLARE_SAMPLE_M + 1e-6
    assert p["skipped"] == []


def test_an_acute_stub_has_the_longer_flare_on_its_acute_side():
    _, st = plan_one(junction(300.0, -45.0))  # to the right, pointing ahead: the acute corner is downstream
    up, down = st["flares"]["upstream"], st["flares"]["downstream"]
    assert down["angle_deg"] == pytest.approx(45.0, abs=1.0) and up["angle_deg"] == pytest.approx(135.0, abs=1.0)
    assert down["tangent_m"] == pytest.approx(8.0 / math.tan(math.radians(22.5)), abs=1.0)
    assert up["tangent_m"] == pytest.approx(8.0 / math.tan(math.radians(67.5)), abs=1.0)
    assert down["tangent_m"] > 4 * up["tangent_m"]
    # At 30 degrees the acute flare's tangent is capped, and its radius with it.
    _, sharp = plan_one(junction(300.0, 30.0))
    f = sharp["flares"]["downstream"]
    assert f["tangent_m"] == pytest.approx(stubs.FLARE_MAX_M, abs=1.0)
    assert f["radius_m"] == pytest.approx(stubs.FLARE_MAX_M * math.tan(math.radians(15.0)), abs=0.3)
    a, b = sharp["mouth"]["rows"]
    assert b - 300 > 300 - a + 15  # the mouth reaches much further along the road ahead


def test_an_open_stub_s_flare_doesn_t_turn_back_to_its_end():
    # Hillborough Road's sharp corner on Huon Road (Hobart), 21 degrees: an arc of 7.4 m, whose last point is 12 cm past
    # its end, so the corner was taken for one that loops round and the road couldn't be joined.
    a = np.radians(np.linspace(0.0, 158.9, 21))
    arc = 7.4 * np.column_stack([np.sin(a), 1 - np.cos(a)])
    back = arc[-1] - 0.12 * np.array([np.cos(a[-1]), np.sin(a[-1])])
    curve = np.vstack([arc, back])
    assert not stubs._flare_shape_ok(curve, 21.1)
    straight = stubs._straight_to_end(curve, 21.1)
    assert stubs._flare_shape_ok(straight, 21.1)
    assert (straight == np.vstack([arc[:-1], back])).all()
    # One that's a corner already is left as it is, and one that loops round for another reason is still refused.
    assert stubs._straight_to_end(arc, 21.1) is arc
    loop = np.vstack([arc, arc[-1] - 5.0 * np.array([np.cos(a[-1]), np.sin(a[-1])])])
    assert stubs._straight_to_end(loop, 21.1) is loop


def test_width_option_surface_and_look_follow_the_road_s_rules():
    _, wide = plan_one(junction(300.0, 90.0), width_factor=1.15)
    assert wide["width_m"] == pytest.approx(5.8 * 1.15) and wide["width_mapped_m"] == 5.8
    _, gravel = plan_one(junction(300.0, 90.0, tags={"surface": "unpaved"}))
    assert (gravel["surface"], gravel["width_m"], gravel["style"]) == ("unsealed", 5.0, "gravel_narrow")
    assert gravel["crown"] == section.CROWN_UNSEALED
    c, sec = road(unsealed=True)
    _, untagged = plan_one(junction(300.0, 90.0), c, sec)  # untagged: as the road is where it meets it
    assert untagged["surface"] == "unsealed"
    _, marked = plan_one(junction(300.0, 90.0, highway="tertiary", closure="major"))
    assert (marked["style"], marked["width_m"]) == ("road", 6.0)


def test_heights_carry_the_road_s_cross_fall_then_the_side_road_s_own_profile():
    edge = GROUND - CROWN * HALF
    _, st = plan_one(junction(300.0, 90.0), dem=flat(GROUND + 1.0))
    z = np.asarray(st["rows"]["z"])
    assert z[0] == pytest.approx(edge, abs=0.01)  # the road's edge
    assert st["blend_m"] == stubs.BLEND_M
    assert z[25:] == pytest.approx(GROUND + 1.0, abs=0.01)  # its own profile, past the blend
    left, right = np.asarray(st["rows"]["z_left"]), np.asarray(st["rows"]["z_right"])
    assert (z - left)[25:] == pytest.approx(CROWN * 2.9, abs=1e-3) and (z - right)[25:] == pytest.approx(CROWN * 2.9,
                                                                                                        abs=1e-3)
    # Well above the road: the blend lengthens so the side road climbs no more than MAX_BLEND_GRADE.
    _, steep = plan_one(junction(300.0, 90.0), dem=flat(GROUND + 8.0))
    zz = np.asarray(steep["rows"]["z"])
    assert steep["blend_m"] == pytest.approx(8.0 / stubs.MAX_BLEND_GRADE, abs=1.0)
    assert np.diff(zz).max() <= 1.6 * stubs.MAX_BLEND_GRADE  # a smoothstep peaks at 1.5 times its mean
    # Each flare starts at the road's edge height.
    assert steep["flares"]["upstream"]["points"][0][2] == pytest.approx(edge, abs=1e-3)


def test_pose_surface_and_ground_for_the_closures():
    _, st = plan_one(junction(300.0, 90.0), dem=flat(GROUND + 1.0))
    at = stubs.pose(st)
    e, n, h, hd = at(12.0)  # the obstacle's distance in from the edge line
    assert (e, n) == pytest.approx((300.0, HALF + 12.0), abs=0.05) and hd == pytest.approx(math.pi / 2, abs=1e-3)
    assert h == pytest.approx(float(np.interp(12.0, st["rows"]["d"], st["rows"]["z"])))
    e, n, h, _ = at(st["length_m"] + 10.0)  # past the end: straight on
    assert n == pytest.approx(HALF + st["length_m"] + 10.0, abs=0.05)
    w = st["width_m"] / 2
    assert stubs.surface_height(st, 37.0, w) == pytest.approx(np.interp(37.0, st["rows"]["d"], st["rows"]["z_left"]))
    assert stubs.surface_height(st, 37.0, 0.0) == pytest.approx(np.interp(37.0, st["rows"]["d"], st["rows"]["z"]))
    verge = stubs.ground_height(st, 37.0, -(w + mesh.VERGE_M))
    assert verge == pytest.approx(stubs.surface_height(st, 37.0, -w) - mesh.VERGE_M * mesh.VERGE_FALL)
    assert stubs.ground_height(st, 37.0, w + 6.0, flat(3.0)) == 3.0  # beyond the verge: the ground


def test_a_stub_overlapping_another_on_the_same_side_tries_smaller_flares_then_a_cluster_then_is_left_out():
    near = [junction(300.0, 90.0, jid=0, highway="tertiary", closure="major"), junction(318.0, 90.0, jid=1)]
    c, sec = road()
    p = stubs.plan(near, c, sec, flat())
    assert [s["junction"] for s in p["stubs"]] == [0, 1]  # 18 m apart: both fit, with smaller flares between
    assert p["stubs"][1]["flares"]["upstream"]["radius_m"] < stubs.FLARE_RADIUS_M
    assert not any("cluster" in s for s in p["stubs"])  # each on its own, as before clusters
    # 3 m apart, 5 degrees between them: their ribbons would run over each other for 40 m, too far to start them
    # further in, so they can't be a cluster either.
    on_top = [junction(300.0, 90.0, jid=0, highway="tertiary", closure="major"), junction(303.0, 85.0, jid=1)]
    p = stubs.plan(on_top, c, sec, flat())
    assert [s["junction"] for s in p["stubs"]] == [0]  # the major road is kept
    assert p["skipped"] == [{"junction": 1, "name": "Side Road 1", "reason": "overlaps"}]
    # One way arm of a road that leaves 8 m from the other and joins it 30 m out: `joins`.
    arm = {**junction(308.0, 90.0, jid=1), "line": [[308.0, 0.0], [306.0, 15.0], [300.5, 30.0], [300.0, 100.0]]}
    p = stubs.plan([on_top[0], arm], c, sec, flat())
    assert p["skipped"] == [{"junction": 1, "name": "Side Road 1", "reason": "joins"}]


def arms(gap=16.0, *, oneway=True, names=("Sherbrooke Road", "Sherbrooke Road"), join=(300.0, 40.0)):
    """Two arms of one road leaving the road `gap` m apart and becoming one road at `join`, on to 100 m."""
    tags = {"oneway": "yes"} if oneway else {}
    x0, x1 = 300.0 - gap / 2, 300.0 + gap / 2
    tail = [list(join), [join[0], 70.0], [join[0], 100.0]]
    a = {**junction(x0, 90.0, jid=0, tags=tags), "name": names[0],
         "line": [[x0, 0.0], [x0 + 2.0, 15.0], *tail]}
    b = {**junction(x1, 90.0, jid=1, tags=tags), "name": names[1],
         "line": [[x1, 0.0], [x1 - 2.0, 15.0], *tail]}
    return [a, b]


def test_two_one_way_arms_that_become_one_road_are_one_stub_down_the_middle_at_that_road_s_width():
    c, sec = road()
    p = stubs.plan(arms(), c, sec, flat())
    assert p["skipped"] == [{"junction": 1, "name": "Sherbrooke Road", "reason": "paired", "with": 0}]
    (st,) = p["stubs"]
    assert st["junction"] == 0 and st["paired_with"] == 1
    # Between the two arms, its mouth reaching over both of their starts.
    assert st["station_m"] == pytest.approx(300.0, abs=0.1)
    assert st["mouth"]["from_m"] < 292.0 and st["mouth"]["to_m"] > 308.0
    xy = np.asarray(st["rows"]["xy"], float)
    assert np.abs(xy[:, 0] - 300.0).max() < 0.5  # down the middle, then on along the joined road
    # The joined road's width: a two-way road of its class, whatever the arms' own lanes or width.
    assert st["width_m"] == pytest.approx(section.width_from_tags({"highway": "residential"})[0])
    narrow = arms()
    for a in narrow:
        a["tags"] = {**a["tags"], "lanes": "1", "width": "3.5"}
    k, _ = stubs._drawn(narrow[0], stubs._Mainline(c, sec), flat(), 1.0)
    assert stubs._pair(narrow[1], k, stubs._Mainline(c, sec))["tags"] == {"highway": "residential"}
    # Its outline holds both arms' starts.
    outline = shapely.Polygon(st["outline"]).buffer(0.05)
    assert outline.contains(shapely.MultiPoint([[292.0, 3.3], [308.0, 3.3]]))


def converging_arms(gap=26.0):
    """Two one-way arms leaving the road `gap` m apart, as Ridge Road's off Mount Dandenong Tourist Road: one
    straight back along the road to where they join, the other curving back round to it, so a line down the middle
    leaves the road far more skewed than either."""
    x0, x1 = 300.0 - gap / 2, 300.0 + gap / 2
    tail = [[268.0, 22.0], [255.0, 30.0], [230.0, 45.0], [210.0, 57.0]]
    tags = {"oneway": "yes"}
    a = {**junction(x0, 120.0, jid=0, tags=tags, highway="tertiary", closure="major"), "name": "Ridge Road",
         "line": [[x0, 0.0], *tail]}
    b = {**junction(x1, 150.0, jid=1, tags=tags, highway="tertiary", closure="major"), "name": "Ridge Road",
         "line": [[x1, 0.0], [305.0, 6.0], [295.0, 10.0], [285.0, 13.0], [276.0, 17.0], *tail]}
    return [a, b]


def test_converging_arms_far_apart_are_drawn_along_the_arm_that_paves_least_not_as_a_slab_down_the_middle(
        monkeypatch):
    c, sec = road()
    (st,) = stubs.plan(converging_arms(), c, sec, flat())["stubs"]
    assert st["paired_with"] is not None
    longest = st["width_m"] + 2 * stubs.FLARE_RADIUS_M + stubs.PAIR_MOUTH_SLACK_M
    mouth = st["mouth"]["to_m"] - st["mouth"]["from_m"]
    assert mouth <= longest
    # Down the middle, as before, its mouth was twice as long and its line leaves the road at 34 degrees.
    monkeypatch.setattr(stubs, "PAIR_SHARES", (0.5,))
    monkeypatch.setattr(stubs, "PAIR_MOUTH_SLACK_M", 1e9)
    (middle,) = stubs.plan(converging_arms(), c, sec, flat())["stubs"]
    assert middle["paired_share"] == 0.5
    assert middle["mouth"]["to_m"] - middle["mouth"]["from_m"] > max(longest, 1.8 * mouth)
    assert abs(middle["angle_deg"]) > abs(st["angle_deg"]) + 10
    paved = (shapely.Polygon(s["outline"]).intersection(shapely.box(0, 0, 1000, 30)).area for s in (st, middle))
    assert next(paved) < 0.8 * next(paved)


def test_a_pair_whose_middle_mouth_is_short_enough_stays_down_the_middle_with_full_flares():
    c, sec = road()
    (st,) = stubs.plan(arms(), c, sec, flat())["stubs"]
    assert st["paired_share"] == 0.5
    assert min(f["radius_m"] for f in st["flares"].values()) > stubs.FLARE_RADIUS_M - 0.5


@pytest.mark.parametrize("skirt", [True, False])
@pytest.mark.parametrize("pair", [arms, converging_arms])
def test_the_pair_s_stub_is_built_with_the_terrain_whole_round_it_and_passes_the_checks(skirt, pair):
    c, sec, plan, rb, b = built(pair(), dem_h=GROUND - 0.4, skirt=skirt)
    assert len(plan) == 1 and plan[0].get("paired_with") is not None
    meshes = (mesh.ribbon_meshes(rb, c["s"], FRAME, skirt=skirt, cut=b.cut, edge_break=b.edge_break) + b.meshes
              + mesh.terrain_meshes(rb, 150.0, flat(GROUND - 0.4), FRAME, fold_skirt=not skirt, extra=b.footprint))
    paved = paved_area(plan)
    around = validate._grid_in(paved.buffer(3.0), 0.43) + [0.0131, 0.0173]
    assert (coverage(triangles(meshes), ac_xz(around)) >= 1).all()
    on_stub = validate._grid_in(paved.buffer(-0.1), 0.61) + [0.0131, 0.0173]
    assert (coverage(triangles(meshes, "1GRASS"), ac_xz(on_stub)) == 0).all()
    assert stubs.faults(plan, meshes, [], c, sec, FRAME) == {}


@pytest.mark.parametrize("kw", [{"oneway": False, "names": ("Side Road 0", "Link Road")}, {"gap": 90.0}])
def test_arms_that_aren_t_a_pair_are_left_out_as_joining_as_before(kw):
    """A two-way link into another road, or arms whose mouths are too far apart, aren't one road's arms."""
    c, sec = road()
    js = arms(**kw)
    p = stubs.plan(js, c, sec, flat())
    assert all("paired_with" not in s for s in p["stubs"])
    assert all(sk["reason"] != "paired" for sk in p["skipped"])


# -- clusters -----------------------------------------------------------------------------------------------------------

def body(st):
    """A stub's ribbon from its first row, road and verges, as stubs.json has it."""
    r = st["rows"]
    k = int(st["ribbon_from_m"])
    xy, hd = np.asarray(r["xy"], float)[k:], np.asarray(r["heading"], float)[k:]
    n = np.column_stack([-np.sin(hd), np.cos(hd)]) * (st["width_m"] / 2 + mesh.VERGE_M)
    return shapely.Polygon(np.vstack([xy + n, (xy - n)[::-1]])).buffer(0)


def test_side_roads_whose_mouths_overlap_on_the_same_side_are_drawn_as_one_cluster():
    c, sec = road()
    pair = [junction(300.0, 90.0, jid=0, highway="tertiary", closure="major"), junction(311.0, 90.0, jid=1)]
    p = stubs.plan(pair, c, sec, flat())
    a, b = p["stubs"]
    assert p["skipped"] == [] and a["cluster"] == b["cluster"] == 0  # one cluster, the major road leading
    # Their mouths share the road's rows; each keeps its own full-size flares, ribbon and record.
    assert a["mouth"]["rows"][0] < b["mouth"]["rows"][0] < a["mouth"]["rows"][1] < b["mouth"]["rows"][1]
    assert min(f["radius_m"] for s in (a, b) for f in s["flares"].values()) > stubs.FLARE_RADIUS_M - 0.5
    assert body(a).intersection(body(b)).area < 0.01
    # Their outlines share out the throat between them: each holds its own centreline, not the other's.
    oa, ob = (shapely.Polygon(s["outline"]) for s in (a, b))
    assert oa.intersection(ob).area < 0.05
    for o, s, other in ((oa, a, b), (ob, b, a)):
        assert o.buffer(0.05).contains(shapely.MultiPoint(s["rows"]["xy"]))
        assert not o.intersects(shapely.MultiPoint(other["rows"]["xy"]))
    # Without clusters (a roundabout's exits), the second is left out as before.
    p = stubs.plan(pair, c, sec, flat(), clusters=False)
    assert [s["junction"] for s in p["stubs"]] == [0] and p["skipped"][0]["reason"] == "overlaps"
    assert "cluster" not in p["stubs"][0]


def test_side_roads_leaving_one_node_start_their_ribbons_further_in_until_they_clear_each_other():
    c, sec = road()
    fork = [junction(300.0, 70.0, jid=0, highway="tertiary", closure="major"), junction(300.0, 100.0, jid=1)]
    alone = {j["id"]: plan_one(j)[1]["ribbon_from_m"] for j in fork}
    p = stubs.plan(fork, c, sec, flat())
    a, b = p["stubs"]
    assert a["cluster"] == b["cluster"] == 0
    assert a["ribbon_from_m"] > alone[0] and b["ribbon_from_m"] >= alone[1]
    assert a["ribbon_from_m"] - alone[0] <= stubs.CLUSTER_PUSH_M
    # Where they start, their ribbons (road and verges) clear each other and each other's outline.
    assert body(a).intersection(body(b)).area < 0.01
    for s, other in ((a, b), (b, a)):
        assert body(s).intersection(shapely.Polygon(other["outline"])).area < 0.01
    # The throat reaches out along each carriageway to its ribbon, so each one's flare carries on along its edge.
    first = int(a["ribbon_from_m"])
    assert all(np.asarray(f["points"])[-1, :2] == pytest.approx(
        np.asarray(a["rows"]["xy"][first]) + (1 if f["stub_side"] == "left" else -1) * a["width_m"] / 2 * np.array(
            [-np.sin(a["rows"]["heading"][first]), np.cos(a["rows"]["heading"][first])]), abs=0.02)
        for f in a["flares"].values())


def test_a_stub_is_cut_short_before_another_part_of_the_route():
    c, sec = road()
    # A side road leaving north, then turning back to run beside the road 12 m off it.
    line = [[300.0, 0.0], [300.0, 30.0], [330.0, 30.0], [400.0, 30.0], [440.0, 30.0]]
    j = {**junction(300.0, 90.0), "line": line, "length_m": 170.0}
    p = stubs.plan([j], c, sec, flat())
    # Its corner is filleted at 8 m, then it stays 30 m off the road for good: kept whole.
    assert p["stubs"][0]["ends"] == "length"
    hairpin = [[600.0, 0.0], [600.0, 40.0], [660.0, 40.0], [660.0, 9.0]]  # comes back to 9 m off the road
    p = stubs.plan([{**junction(600.0, 90.0), "line": hairpin}], c, sec, flat())
    st = p["stubs"][0]
    assert st["ends"] == "clipped"
    end = np.asarray(st["rows"]["xy"][-1])
    assert end[1] > HALF + 2.9 + 2 * mesh.VERGE_M  # its verge stays off the road's


def test_a_stub_whose_mouth_would_leave_a_timing_gate_nowhere_to_stand_is_left_out():
    c, sec = road(n=131)  # a 130 m road: the start gate may only move between 46 and 65 m
    p = stubs.plan([junction(55.0, 90.0, length=60.0)], c, sec, flat())
    assert p["stubs"] == [] and p["skipped"][0]["reason"] == "timing_gate"
    p = stubs.plan([junction(55.0, 90.0, length=60.0)], *road(), flat())  # on a long road it moves the gate instead
    assert len(p["stubs"]) == 1


def test_the_mouth_reaches_over_the_flares_and_the_side_road_takes_in_the_stub():
    c, sec = road()
    j = junction(300.0, 90.0)
    _, st = plan_one(j)
    (plain,) = junctions.mouths([j], c["s"], c["xy"], c["heading"], sec["half_left"], sec["half_right"])
    (grown,) = junctions.mouths([j], c["s"], c["xy"], c["heading"], sec["half_left"], sec["half_right"],
                                stubs=stubs.by_junction([st]))
    assert grown.s0 == st["mouth"]["from_m"] - junctions.MOUTH_MARGIN_M < plain.s0
    assert grown.s1 == st["mouth"]["to_m"] + junctions.MOUTH_MARGIN_M > plain.s1
    corner = shapely.Point(300.0 + 2.9 + 2.0, HALF + 1.0)  # on the flare, off the mapped carriageway
    assert grown.corridor().contains(corner) and not plain.corridor().contains(corner)


# -- the meshes --------------------------------------------------------------------------------------------------------

def built(junction_list, dem_h=GROUND, gravel=False, skirt=True):
    c, sec = road(unsealed=gravel)
    plan = stubs.plan(junction_list, c, sec, flat(dem_h))["stubs"]
    caps = stubs.mainline_caps(plan, c["xy"], c["heading"])
    rb = mesh.build_ribbon(c["xy"], c["z"], c["heading"], c["curvature"], sec["half_left"], sec["half_right"],
                           sec["slope_left"], sec["slope_right"], flat(dem_h), skirt_cap_l=caps[0], skirt_cap_r=caps[1])
    b = stubs.build(plan, rb, c["s"], FRAME, flat(dem_h), skirt=skirt, main_xy=c["xy"])
    return c, sec, plan, rb, b


def triangles(meshes, prefix=None):
    out = [m.positions.astype(float)[m.triangles] for m in meshes if prefix is None or m.name.startswith(prefix)]
    return np.concatenate(out)


def coverage(tris, xz):
    """How many triangles cover each AC x/z point (strictly inside)."""
    a, b, c = tris[:, 0, [0, 2]], tris[:, 1, [0, 2]], tris[:, 2, [0, 2]]
    v0, v1 = c - a, b - a
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    keep = np.abs(den) > 1e-9
    a, v0, v1, den = a[keep], v0[keep], v1[keep], den[keep]
    out = np.zeros(len(xz), int)
    for k, p in enumerate(xz):
        v2 = p - a
        u = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
        v = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
        out[k] = int(((u > 1e-6) & (v > 1e-6) & (u + v < 1 - 1e-6)).sum())
    return out


def ac_xz(points):
    p = np.asarray(points, float).reshape(-1, 2)
    return FRAME.to_ac(p[:, 0], p[:, 1], np.zeros(len(p)))[:, [0, 2]]


@pytest.mark.parametrize("deg", [90.0, -45.0, 120.0])
def test_the_throat_joins_the_road_s_edge_and_the_stub_without_a_crack_or_an_overlap(deg):
    c, sec, plan, rb, b = built([junction(300.0, deg)])
    (st,) = plan
    side = junctions.SIDE_CODE[st["side"]]
    a, bb = st["mouth"]["rows"]
    road_meshes = mesh.ribbon_meshes(rb, c["s"], FRAME, cut=b.cut, edge_break=b.edge_break) + b.meshes
    stub_road = triangles(b.meshes, "1ROAD_J")
    # The throat shares the road's edge vertices across the mouth, and the stub ribbon's first row, exactly.
    col = rb.road_cols.start if side == "L" else rb.road_cols.stop - 1
    edge = FRAME.to_ac(rb.e[a:bb + 1, col], rb.n[a:bb + 1, col], rb.h[a:bb + 1, col]).astype(np.float32)
    verts = {tuple(v) for v in stub_road.reshape(-1, 3).astype(np.float32).tolist()}
    assert all(tuple(v) in verts for v in edge.tolist())
    # Every point of the paved outline and a metre either side of the road's edge is road, exactly once.
    paved = shapely.Polygon(st["outline"]).buffer(0)
    # Off the stations and the ribbon's columns, so no point falls on an edge two triangles share.
    xs, ys = np.meshgrid(np.arange(paved.bounds[0] + 0.013, paved.bounds[2], 0.37),
                         np.arange(-HALF + 0.217, paved.bounds[3], 0.37))
    pts = np.column_stack([xs.ravel(), ys.ravel()])
    inside = shapely.contains_xy(paved.buffer(-0.02), pts[:, 0], pts[:, 1]) | (np.abs(pts[:, 1]) < HALF - 0.05)
    count = coverage(triangles(road_meshes, "1ROAD"), ac_xz(pts[inside]))
    assert (count == 1).all()


def test_the_road_s_verge_is_cut_across_the_mouth_and_a_mown_verge_follows_each_flare():
    c, sec, plan, rb, b = built([junction(300.0, 90.0)])
    (st,) = plan
    a, bb = st["mouth"]["rows"]
    assert b.cut["L"][a:bb].all() and b.cut["L"].sum() == bb - a and not b.cut["R"].any()
    verges = [m for m in mesh.ribbon_meshes(rb, c["s"], FRAME, cut=b.cut) if m.name.endswith("L") and "_V" in m.name]
    xz = np.concatenate([m.positions[m.triangles].mean(axis=1)[:, [0, 2]] for m in verges])
    assert not ((xz[:, 0] > a + 0.01) & (xz[:, 0] < bb - 0.01)).any()  # no verge triangle across the mouth
    # The flares' verges share the road's verge vertex at each tangent point.
    grass = triangles(b.meshes, "1GRASS_J").reshape(-1, 3).astype(np.float32)
    vg = {tuple(v) for v in grass.tolist()}
    for row in (a, bb):
        col = rb.road_cols.start - 1
        p = FRAME.to_ac(rb.e[row, col], rb.n[row, col], rb.h[row, col]).astype(np.float32)
        assert tuple(p.tolist()) in vg


def test_the_edge_line_breaks_across_the_mouth_by_texture_coordinates():
    c, sec, plan, rb, b = built([junction(300.0, 90.0)])
    a, bb = plan[0]["mouth"]["rows"]
    plain = mesh.ribbon_meshes(rb, c["s"], FRAME)
    broken = mesh.ribbon_meshes(rb, c["s"], FRAME, edge_break=b.edge_break)
    (r0,) = [m for m in plain if m.name == "1ROAD_001"]  # rows 200-400
    (r1,) = [m for m in broken if m.name == "1ROAD_001"]
    u0, u1 = r0.uvs[:, 0].reshape(-1, 5), r1.uvs[:, 0].reshape(-1, 5)
    rows = np.arange(200, 401)
    mouth = (rows > a) & (rows < bb)
    line_outer = textures.edge_line_u("road_marked")
    assert (u1[mouth, 0] > line_outer).all() and (u1[mouth, 0] < 0.1).all()  # inside the line: plain asphalt
    assert (u1[~mouth] == u0[~mouth]).all() and (u1[:, 1:] == u0[:, 1:]).all()  # nothing else moves
    assert np.array_equal(r1.positions, r0.positions)
    # A gravel road has no lines, so nothing changes.
    c, sec, plan, rb, b = built([junction(300.0, 90.0)], gravel=True)
    g0 = mesh.ribbon_meshes(rb, c["s"], FRAME, style=sec["style"])
    g1 = mesh.ribbon_meshes(rb, c["s"], FRAME, style=sec["style"], edge_break=b.edge_break)
    assert all(np.array_equal(m.uvs, n.uvs) for m, n in zip(g0, g1))
    # road_plain's line is further in (it's drawn for 4 m): its break is too.
    assert textures.edge_line_u("road_plain") > line_outer and textures.edge_line_u("gravel_road") == 0.0


@pytest.mark.parametrize("skirt", [True, False])
def test_the_terrain_fits_round_the_stub_with_no_gap_and_nothing_over_it(skirt):
    c, sec, plan, rb, b = built([junction(300.0, 70.0)], dem_h=GROUND - 0.4, skirt=skirt)
    (st,) = plan
    meshes = (mesh.ribbon_meshes(rb, c["s"], FRAME, skirt=skirt, cut=b.cut, edge_break=b.edge_break) + b.meshes
              + mesh.terrain_meshes(rb, 150.0, flat(GROUND - 0.4), FRAME, fold_skirt=not skirt, extra=b.footprint))
    paved = shapely.Polygon(st["outline"]).buffer(0)
    around = validate._grid_in(paved.buffer(3.0), 0.43)
    ground = triangles(meshes)
    count = coverage(ground, ac_xz(around))
    assert (count >= 1).all()  # no hole round it
    on_stub = validate._grid_in(paved.buffer(-0.05), 0.61)
    terrain = triangles(meshes, "1GRASS")
    assert (coverage(terrain, ac_xz(on_stub)) == 0).all()  # no ground under or over its road
    # The terrain shares the stub ribbon's outline vertices.
    sb = b.footprint.ribbons[0]
    tv = {tuple(v) for v in triangles(meshes, "1GRASS_T").reshape(-1, 3).astype(np.float32).tolist()}
    far = FRAME.to_ac(sb.e[-1, 0], sb.n[-1, 0], sb.h[-1, 0]).astype(np.float32)
    assert tuple(far.tolist()) in tv


# Skewed stubs whose first row meets the road's skirt at a sharp corner. The row's skirt ends in a 5 m step, and here a
# terrain lattice point stands close enough to that edge to keep it out of a plain Delaunay triangulation: the
# triangles reaching across it were dropped, leaving holes of about 3 m2 (`mesh._constrain`).
SHARP_CORNERS = [(301.6, 45.0), (301.6, -25.0), (302.4, 155.0)]


def ground_round(junction_list, skirt=True, corridor_m=150.0):
    c, sec, plan, rb, b = built(junction_list, dem_h=GROUND - 0.4, skirt=skirt)
    meshes = (mesh.ribbon_meshes(rb, c["s"], FRAME, skirt=skirt, cut=b.cut, edge_break=b.edge_break) + b.meshes
              + mesh.terrain_meshes(rb, corridor_m, flat(GROUND - 0.4), FRAME, fold_skirt=not skirt, extra=b.footprint))
    return c, sec, plan, rb, b, meshes


@pytest.mark.parametrize("skirt", [True, False])
@pytest.mark.parametrize("x, deg", SHARP_CORNERS)
def test_a_skewed_stub_at_a_sharp_corner_leaves_no_hole_in_the_terrain(x, deg, skirt):
    c, sec, plan, rb, b, meshes = ground_round([junction(x, deg)], skirt)
    (st,) = plan
    paved = shapely.Polygon(st["outline"]).buffer(0)
    # All the ground within 12 m of the stub, off the lattice's rows and columns, is covered.
    around = validate._grid_in(paved.buffer(12.0), 0.37) + [0.0131, 0.0173]
    assert not np.isnan(validate._Cover(triangles(meshes)).top(ac_xz(around))).any()
    # And no terrain reaches over the stub's road.
    on_stub = validate._grid_in(paved.buffer(-0.1), 0.61) + [0.0131, 0.0173]
    assert np.isnan(validate._Cover(triangles(meshes, "1GRASS_T")).top(ac_xz(on_stub))).all()
    # Every edge of the ground the road and its stub take is an edge of a terrain triangle: none reaches across it. (Bar
    # those at a crossing of two pieces' outlines, which the terrain meets lying over both: the next test.)
    index, _, _, footprint = mesh._footprint(rb, b.footprint)
    terrain = np.round(triangles(meshes, "1GRASS_T")[:, :, [0, 2]].astype(np.float32), 3)
    have = {frozenset((tuple(p), tuple(q))) for t in terrain.tolist() for p, q in zip(t, t[1:] + t[:1])}
    seg = mesh._outline_segments(footprint)
    piece = np.array([[(float(x), float(y)) in index for x, y in pair.tolist()] for pair in seg]).all(axis=1)
    ends = np.round(ac_xz(seg[piece].reshape(-1, 2)).astype(np.float32), 3).reshape(-1, 2, 2)
    assert piece.sum() > 0.9 * len(seg)
    assert all(frozenset((tuple(p), tuple(q))) in have for p, q in ends.tolist())


# Far from the track's origin, where a 32-bit float keeps a point only to about half a millimetre (Esperance Coast
# Road's junction 006 stands 4.4 km out).
FAR = LocalFrame(-4000.0, 4400.0, 0.0)


@pytest.mark.parametrize("skirt", [True, False])
@pytest.mark.parametrize("x, deg", [(301.6, 45.0), (300.0, 90.0), (300.0, 145.0)])
def test_where_a_stub_s_skirt_crosses_the_road_s_the_terrain_meets_both_without_a_crack(x, deg, skirt, monkeypatch):
    """Esperance Coast Road (18 Nov 2026): the hole check found ground missing where a stub's skirt reached over the
    road's. The terrain had a point on the crossing, which neither skirt has: rounded to 32-bit floats 4.4 km from the
    origin, its edges and the skirts' no longer met, and cracks a fraction of a millimetre wide opened between them.
    Skirts stop short of each other now, and cross only where two roads' verges are within a metre: here they meet half
    way, as they did."""
    monkeypatch.setattr(stubs, "SKIRTS_APART_M", 0.0)
    c, sec = road()
    dem = flat(GROUND - 0.4)
    plan = stubs.plan([junction(x, deg)], c, sec, dem)["stubs"]
    caps = stubs.mainline_caps(plan, c["xy"], c["heading"])
    rb = mesh.build_ribbon(c["xy"], c["z"], c["heading"], c["curvature"], sec["half_left"], sec["half_right"],
                           sec["slope_left"], sec["slope_right"], dem, skirt_cap_l=caps[0], skirt_cap_r=caps[1])
    b = stubs.build(plan, rb, c["s"], FAR, dem, skirt=skirt, main_xy=c["xy"])
    meshes = (mesh.ribbon_meshes(rb, c["s"], FAR, skirt=skirt, cut=b.cut, edge_break=b.edge_break) + b.meshes
              + mesh.terrain_meshes(rb, 150.0, dem, FAR, fold_skirt=not skirt, extra=b.footprint))
    index, _, _, footprint = mesh._footprint(rb, b.footprint)
    # The crossings: the corners of the footprint's outline that no piece has, with the outline's points either side.
    crossings = []
    for ring in [footprint.exterior, *footprint.interiors]:
        pts = np.asarray(ring.coords)[:-1]
        for k in range(len(pts)):
            if (float(pts[k, 0]), float(pts[k, 1])) not in index:
                crossings += [(pts[k], pts[k - 1]), (pts[k], pts[(k + 1) % len(pts)])]
    assert len(crossings) >= 4  # two skirts crossing, at least
    # The ground right along the outline out from each crossing, a fifth of a millimetre either side, is all covered.
    probes = []
    for at, towards in crossings:
        d = towards - at
        across = np.array([-d[1], d[0]]) / np.hypot(*d)
        for t in np.linspace(0.001, 0.5, 200) / max(float(np.hypot(*d)), 0.5):
            probes += [at + d * t + across * o for o in (-2e-4, -1e-4, 0.0, 1e-4, 2e-4)]
    probes = np.array(probes)
    xz = FAR.to_ac(probes[:, 0], probes[:, 1], np.zeros(len(probes)))[:, [0, 2]]
    ground = np.concatenate([m.positions.astype(float)[m.triangles] for m in meshes if validate.is_ground_mesh(m.name)])
    ground = ground[np.hypot(*(ground[:, 0, [0, 2]] - xz.mean(axis=0)).T) < 80.0]
    assert not np.isnan(validate._Cover(ground).top(xz)).any()
    # Nor is any crossing a terrain point: there it would meet both skirts' edges in T-junctions.
    terrain = triangles(meshes, "1GRASS_T").reshape(-1, 3)[:, [0, 2]]
    terrain = terrain[np.hypot(*(terrain - xz.mean(axis=0)).T) < 80.0]
    spots = FAR.to_ac(*np.array([at for at, _ in crossings]).T, np.zeros(len(crossings)))[:, [0, 2]]
    assert np.hypot(*(terrain[:, None, :] - spots[None, :, :]).transpose(2, 0, 1)).min() > 1e-3


def test_stub_meshes_are_named_by_surface_and_packed_by_material():
    c, sec, plan, rb, b = built([junction(300.0, 90.0, jid=0),
                                 junction(600.0, 90.0, jid=1, tags={"surface": "gravel"}),
                                 junction(650.0, -90.0, jid=2, tags={"surface": "gravel"})])
    names = sorted(m.name for m in b.meshes)
    assert names == ["1GRASS_J000", "1GRASS_J001", "1GRAVEL_J001N", "1ROAD_J000"]
    assert {m.material for m in b.meshes} == {"road", "gravel_narrow", "grass"}
    assert b.stats["stubs"] == 3 and b.stats["vertices"] == sum(len(m.positions) for m in b.meshes)
    for m in b.meshes:
        m.validate()
        assert np.allclose(np.linalg.norm(m.normals, axis=1), 1.0, atol=1e-3)


def test_a_side_street_has_no_painted_lines_and_a_bigger_side_road_has():
    edge, middle = textures.edge_line_u("road_marked"), textures.LINE_W_M / 2 / textures.ROAD_MARKED_WIDTH_M
    for highway, tags, bare in (("residential", {}, True), ("residential", {"lane_markings": "yes"}, False),
                                ("tertiary", {}, False)):
        _, _, plan, _, b = built([junction(300.0, 90.0, highway=highway, tags=tags)])
        assert plan[0].get("bare", False) is bare
        m = next(m for m in b.meshes if m.name.startswith("1ROAD_J"))
        u = np.asarray(m.uvs)[:, 0][np.asarray(m.triangles)]
        assert bool(u.min() > edge) is bare
        assert bool(((u.min(axis=1) < 0.5 - middle) & (u.max(axis=1) >= 0.5)).any()) is not bare


def test_ribbon_skirt_caps_hold_the_skirt_short_and_leave_the_verge_alone():
    c, sec = road(n=201)
    args = (c["xy"], c["z"], c["heading"], c["curvature"], sec["half_left"], sec["half_right"], sec["slope_left"],
            sec["slope_right"], flat())
    plain = mesh.build_ribbon(*args)
    cap = np.full(201, np.inf)
    cap[100] = HALF + 5.0
    capped = mesh.build_ribbon(*args, skirt_cap_l=cap, skirt_cap_r=np.full(201, np.inf))
    lc = plain.road_cols.start
    assert capped.n[100, lc - 1] == pytest.approx(plain.n[100, lc - 1])  # the verge keeps its 2 m
    assert capped.n[100, 0] == pytest.approx(HALF + 5.0)  # the skirt stops at the cap
    assert capped.n[50, 0] == pytest.approx(plain.n[50, 0])
    tight = np.full(201, HALF)  # never less than 0.5 m past the verge
    assert mesh.build_ribbon(*args, skirt_cap_l=tight, skirt_cap_r=tight).n[100, 0] == pytest.approx(
        HALF + mesh.VERGE_M + 0.5)


CLUSTERS = {
    "apart": [junction(300.0, 90.0, jid=0, highway="tertiary", closure="major"), junction(311.0, 90.0, jid=1)],
    "one_node": [junction(300.0, 70.0, jid=0, highway="tertiary", closure="major"), junction(300.0, 100.0, jid=1)],
    "skewed": [junction(300.0, -60.0, jid=0, highway="tertiary", closure="major"), junction(306.0, -110.0, jid=1)],
}


def paved_area(plan):
    return shapely.union_all([shapely.Polygon(st["outline"]).buffer(0) for st in plan])


@pytest.mark.parametrize("name", CLUSTERS)
def test_a_cluster_s_throat_joins_the_road_s_edge_and_each_stub_without_a_crack_or_an_overlap(name):
    c, sec, plan, rb, b = built(CLUSTERS[name])
    assert len(plan) == 2 and plan[0]["cluster"] == plan[1]["cluster"] and b.stats["clusters"] == 1
    side = junctions.SIDE_CODE[plan[0]["side"]]
    lo, hi = min(st["mouth"]["rows"][0] for st in plan), max(st["mouth"]["rows"][1] for st in plan)
    # The road's verge is cut and its edge line broken across the whole of the merged mouth, and nowhere else.
    assert b.cut[side][lo:hi].all() and b.cut[side].sum() == hi - lo
    assert b.edge_break[side][lo + 1:hi].all() and b.edge_break[side].sum() == hi - lo - 1
    # One throat shares the road's edge vertices across it, and each ribbon's first row, exactly.
    col = rb.road_cols.start if side == "L" else rb.road_cols.stop - 1
    stub_road = triangles(b.meshes, "1ROAD_J")
    verts = {tuple(v) for v in stub_road.reshape(-1, 3).astype(np.float32).tolist()}
    edge = FRAME.to_ac(rb.e[lo:hi + 1, col], rb.n[lo:hi + 1, col], rb.h[lo:hi + 1, col]).astype(np.float32)
    assert all(tuple(v) in verts for v in edge.tolist())
    for sb in b.footprint.ribbons:
        rc = sb.road_cols
        row = FRAME.to_ac(sb.e[0, rc], sb.n[0, rc], sb.h[0, rc]).astype(np.float32)
        assert sum(tuple(v) in verts for v in row.tolist()) == rc.stop - rc.start
    # Every point of the paved outlines and a metre either side of the road's edge is road, exactly once.
    road_meshes = mesh.ribbon_meshes(rb, c["s"], FRAME, cut=b.cut, edge_break=b.edge_break) + b.meshes
    paved = paved_area(plan)
    minx, miny, maxx, maxy = paved.bounds
    xs, ys = np.meshgrid(np.arange(minx + 0.013, maxx, 0.37), np.arange(min(miny, -HALF) + 0.217, max(maxy, HALF), 0.37))
    pts = np.column_stack([xs.ravel(), ys.ravel()])
    inside = shapely.contains_xy(paved.buffer(-0.02), pts[:, 0], pts[:, 1]) | (np.abs(pts[:, 1]) < HALF - 0.05)
    assert (coverage(triangles(road_meshes, "1ROAD"), ac_xz(pts[inside])) == 1).all()


def test_only_a_cluster_s_outer_flares_have_mown_verges_and_the_ground_between_its_side_roads_is_terrain():
    c, sec, plan, rb, b = built(CLUSTERS["apart"], dem_h=GROUND - 0.4)
    lo, hi = min(st["mouth"]["rows"][0] for st in plan), max(st["mouth"]["rows"][1] for st in plan)
    # A flare's verge starts on the road's verge vertex at each end of the merged mouth, and there are two.
    grass = triangles(b.meshes, "1GRASS_J").reshape(-1, 3).astype(np.float32)
    vg = {tuple(v) for v in grass.tolist()}
    col = rb.road_cols.start - 1
    for row in (lo, hi):
        assert tuple(FRAME.to_ac(rb.e[row, col], rb.n[row, col], rb.h[row, col]).astype(np.float32).tolist()) in vg
    assert len(b.footprint.patches) == 3  # the merged throat and the two outer flares' verges
    # Between the two side roads the terrain reaches the inner flares' edges, sharing their points.
    meshes = (mesh.ribbon_meshes(rb, c["s"], FRAME, cut=b.cut, edge_break=b.edge_break) + b.meshes
              + mesh.terrain_meshes(rb, 150.0, flat(GROUND - 0.4), FRAME, extra=b.footprint))
    gore = b.footprint.edges[-1]
    assert len(gore[0]) > 5 and (np.asarray(gore[0])[:, 0] > 302.0).all() and (np.asarray(gore[0])[:, 0] < 309.0).all()
    tv = {tuple(v) for v in triangles(meshes, "1GRASS_T").reshape(-1, 3).astype(np.float32).tolist()}
    pts = FRAME.to_ac(gore[0][:, 0], gore[0][:, 1], gore[1]).astype(np.float32)
    assert all(tuple(v) in tv for v in pts.tolist())


@pytest.mark.parametrize("skirt", [True, False])
@pytest.mark.parametrize("name", CLUSTERS)
def test_the_terrain_fits_round_a_cluster_with_no_gap_and_nothing_over_it(name, skirt):
    c, sec, plan, rb, b = built(CLUSTERS[name], dem_h=GROUND - 0.4, skirt=skirt)
    meshes = (mesh.ribbon_meshes(rb, c["s"], FRAME, skirt=skirt, cut=b.cut, edge_break=b.edge_break) + b.meshes
              + mesh.terrain_meshes(rb, 150.0, flat(GROUND - 0.4), FRAME, fold_skirt=not skirt, extra=b.footprint))
    paved = paved_area(plan)
    # Off the rows and the ribbons' columns, so no point falls on an edge two triangles share.
    around = validate._grid_in(paved.buffer(3.0), 0.43) + [0.0131, 0.0173]
    assert (coverage(triangles(meshes), ac_xz(around)) >= 1).all()  # no hole round it, or between its side roads
    on_stub = validate._grid_in(paved.buffer(-0.1), 0.61) + [0.0131, 0.0173]
    assert (coverage(triangles(meshes, "1GRASS"), ac_xz(on_stub)) == 0).all()  # no ground under or over its road
    assert stubs.faults(plan, meshes, [], c, sec, FRAME) == {}


def test_a_cluster_that_won_t_make_one_patch_is_drawn_as_its_lead_and_the_checks_leave_out_the_rest(monkeypatch):
    def refuse(legs, rb):
        raise stubs._NoCluster("not one piece")

    monkeypatch.setattr(stubs, "_cluster_throat", refuse)
    c, sec, plan, rb, b = built(CLUSTERS["apart"], dem_h=GROUND - 0.4)
    assert "clusters" not in b.stats and len(b.footprint.ribbons) == 1
    ground = (mesh.ribbon_meshes(rb, c["s"], FRAME, cut=b.cut, edge_break=b.edge_break) + b.meshes
              + mesh.terrain_meshes(rb, 150.0, flat(GROUND - 0.4), FRAME, extra=b.footprint))
    found = stubs.faults(plan, ground, [], c, sec, FRAME)
    assert list(found) == [1] and "not_drawn" in found[1]
    # Built again without it (`settle`), the lead is a stub on its own, and sound.
    b = stubs.build(plan[:1], rb, c["s"], FRAME, flat(GROUND - 0.4), skirt=True, main_xy=c["xy"])
    ground = (mesh.ribbon_meshes(rb, c["s"], FRAME, cut=b.cut, edge_break=b.edge_break) + b.meshes
              + mesh.terrain_meshes(rb, 150.0, flat(GROUND - 0.4), FRAME, extra=b.footprint))
    assert stubs.faults(plan[:1], ground, [], c, sec, FRAME) == {}


def test_a_stub_whose_throat_can_t_be_triangulated_is_left_out_not_the_build(monkeypatch):
    # Dec 2026, in Sydney: GEOS found no convex corner on one side road's outline, and the build crashed.
    c, sec, plan, rb, _ = built([junction(300.0, 90.0, jid=0), junction(600.0, 90.0, jid=1)], dem_h=GROUND - 0.4)
    real, bad = stubs._triangulate, []

    def refuse(boundary, inner, keep=False):
        if boundary[:, 0].mean() < boundary_split:
            bad.append(1)
            raise ValueError("throat could not be triangulated")
        return real(boundary, inner, keep)

    boundary_split = float(c["xy"][450, 0])
    monkeypatch.setattr(stubs, "_triangulate", refuse)
    b = stubs.build(plan, rb, c["s"], FRAME, flat(GROUND - 0.4), skirt=True, main_xy=c["xy"])
    ground = (mesh.ribbon_meshes(rb, c["s"], FRAME, cut=b.cut, edge_break=b.edge_break) + b.meshes
              + mesh.terrain_meshes(rb, 150.0, flat(GROUND - 0.4), FRAME, extra=b.footprint))
    found = stubs.faults(plan, ground, [], c, sec, FRAME)
    assert bad and list(found) == [0] and "not_drawn" in found[0]


def test_an_outline_that_crosses_itself_is_refused_by_name():
    bow = np.array([[0.0, 0.0], [10.0, 10.0], [10.0, 0.0], [0.0, 10.0]]) + [340000.0, 6250000.0]
    with pytest.raises(ValueError, match="triangulated"):
        stubs._triangulate(bow, np.zeros((0, 2)))


def test_side_caps_keep_each_skirt_nearer_its_own_centreline():
    xy = np.column_stack([np.arange(10.0), np.zeros(10)])
    nrm = np.tile([0.0, 1.0], (10, 1))
    cap_l, cap_r = stubs.side_caps(xy, nrm, np.array([[5.0, 10.0]]), 30.0)
    short = stubs.SKIRTS_APART_M
    assert cap_l[5] == pytest.approx(5.0 - short) and np.isinf(cap_r).all()  # half way, straight across
    assert cap_l[0] == pytest.approx((25 + 100) / 20 - short)  # D^2 / 2a, further along


@pytest.mark.parametrize("deg", [45.0, 90.0, 145.0])
def test_the_ground_between_two_skirts_shares_every_point_of_both_edges(deg):
    """Meeting half way, the two skirts' edges crossed and ran along each other with their points at different places,
    up to 5 cm apart in height on uneven ground: slits of sky. So neither reaches the other, and every edge of theirs is
    an edge of the terrain's."""
    c, sec = road()

    def dem(e, n):
        return GROUND - 1.5 + 0.8 * np.sin(np.asarray(e, float) / 1.7) * np.cos(np.asarray(n, float) / 2.3)

    plan = stubs.plan([junction(300.0, deg)], c, sec, dem)["stubs"]
    caps = stubs.mainline_caps(plan, c["xy"], c["heading"])
    rb = mesh.build_ribbon(c["xy"], c["z"], c["heading"], c["curvature"], sec["half_left"], sec["half_right"],
                           sec["slope_left"], sec["slope_right"], dem, skirt_cap_l=caps[0], skirt_cap_r=caps[1])
    b = stubs.build(plan, rb, c["s"], FRAME, dem, skirt=True, main_xy=c["xy"])
    index, _, _, footprint = mesh._footprint(rb, b.footprint)
    corners = [tuple(map(float, p)) for ring in [footprint.exterior, *footprint.interiors] for p in ring.coords]
    assert all(p in index for p in corners)


# -- validation --------------------------------------------------------------------------------------------------------

def kn5_nodes(meshes):
    return {"nodes": [{"class": 1, "name": "root"}] + [
        {"class": 2, "name": m.name, "vertices": {"pos": m.positions}, "indices": m.triangles.astype(np.uint16).ravel()}
        for m in meshes]}


def stub_check(st, c, sec):
    return validate.stub_check(st, c["s"], c["xy"], c["heading"], sec["half_left"], sec["half_right"], FRAME)


def test_the_validator_passes_joined_stubs_and_warns_of_a_gap_or_ground_over_one():
    c, sec, plan, rb, b = built([junction(300.0, 90.0)], dem_h=GROUND - 0.4)
    (st,) = plan
    meshes = (mesh.ribbon_meshes(rb, c["s"], FRAME, cut=b.cut, edge_break=b.edge_break) + b.meshes
              + mesh.terrain_meshes(rb, 150.0, flat(GROUND - 0.4), FRAME, extra=b.footprint))
    check = validate.JunctionCheck("Side Road 0", shapely.box(0, 0, 1, 1), shapely.box(0, 0, 1, 1),
                                   stub_check(st, c, sec))
    rep = validate.Report()
    validate.stub_checks(rep, "main", kn5_nodes(meshes), [check])
    assert rep.failed == [] and len(rep.passed) == 4
    no_stub = [m for m in meshes if not m.name.startswith("1ROAD_J")]
    rep = validate.Report()
    validate.stub_checks(rep, "main", kn5_nodes(no_stub), [check])
    # Warnings, not failures: the mesh stage leaves out a stub that fails these, so one is never a build's end.
    assert rep.failed == []
    assert any("drawn as road" in w for w in rep.warnings) and any("no gap" in w for w in rep.warnings)
    lifted = [m if not m.name.startswith("1GRASS_T") else
              type(m)(m.name, m.material, m.positions + np.float32([0, 2.0, 0]), m.normals, m.uvs, m.triangles)
              for m in meshes]
    extra_ground = mesh.soup_meshes("1GRASS_X", "grass", [(np.array([[290.0, 5.0, 20.0], [310.0, 5.0, 20.0],
                                                                    [300.0, 30.0, 20.0]]),
                                                           np.zeros((3, 2)), np.array([[0, 1, 2]]))], FRAME)
    rep = validate.Report()
    validate.stub_checks(rep, "main", kn5_nodes(lifted + extra_ground), [check])
    assert rep.failed == [] and any("no ground above" in w for w in rep.warnings)


def test_the_validator_fails_a_hole_in_the_ground_beside_a_stub_and_passes_the_ground_whole(monkeypatch):
    # The corridor reaches far enough that the world's edge is more than validate.GROUND_NEAR_M from any road.
    c, sec, plan, rb, b, meshes = ground_round([junction(*SHARP_CORNERS[0])], corridor_m=260.0)
    rep = validate.Report()
    validate.ground_checks(rep, "main", kn5_nodes(meshes))
    assert rep.failed == [] and any("no hole in the ground" in p for p in rep.passed)
    # One terrain triangle taken out 4 m beside the stub: a failure, since a car leaving the road there would fall
    # through the world.
    (st,) = plan
    spot = ac_xz(np.asarray(shapely.Polygon(st["outline"]).buffer(4.0).exterior.coords[0]))[0]
    holed = []
    for m in meshes:
        if m.name.startswith("1GRASS_T"):
            under = np.array([coverage(t[None], spot[None])[0] > 0 for t in m.positions.astype(float)[m.triangles]])
            m = type(m)(m.name, m.material, m.positions, m.normals, m.uvs, m.triangles[~under])
        holed.append(m)
    assert sum(len(m.triangles) for m in holed) == sum(len(m.triangles) for m in meshes) - 1
    rep = validate.Report()
    validate.ground_checks(rep, "main", kn5_nodes(holed))
    assert len(rep.failed) == 1 and "no hole in the ground" in rep.failed[0] and "points uncovered" in rep.failed[0]
    # It would have caught the holes a plain Delaunay triangulation left at this sharp corner.
    monkeypatch.setattr(mesh, "_constrain", lambda pts, hts, tri, keep, corridor, footprint: (
        pts, hts, tri[keep], np.zeros((0, 3, 3))))
    *_, plain = ground_round([junction(*SHARP_CORNERS[0])], corridor_m=260.0)
    rep = validate.Report()
    validate.ground_checks(rep, "main", kn5_nodes(plain))
    assert len(rep.failed) == 1 and "no hole in the ground" in rep.failed[0]


def test_the_line_two_pieces_of_ground_meet_along_is_no_hole_but_a_slit_is():
    def ground(gap):
        """Two pieces either side of z = 0, the far one's edge with a corner part way along that stands off by `gap`; and a
        road on top, whose edge is GROUND_PROBE_M short of that corner."""
        z = gap / 2 - validate.GROUND_PROBE_M
        corners = [(-9, 0), (9, 0), (0, -9), (-9, 0), (1, gap), (0, 9), (1, gap), (9, 0), (0, 9),
                   (0.9, z), (1.1, z), (1, -0.5)]
        pos = np.array([(x, 0.0, z) for x, z in corners], dtype=np.float32)
        nodes = [{"name": name, "class": 2, "vertices": {"pos": pos[k]}, "indices": np.arange(len(pos[k]))}
                 for name, k in (("1GRASS_T000", slice(9)), ("1ROAD_000", slice(9, 12)))]
        return validate.ground_holes({"nodes": nodes}, near_m=3.0)[0]

    assert not len(ground(0.0001))
    slit = ground(0.004)
    assert len(slit) and np.allclose(slit[:, 1], 0.002, atol=1e-3)


@pytest.mark.parametrize("name", CLUSTERS)
def test_the_validator_passes_a_cluster_s_stubs(name):
    c, sec, plan, rb, b = built(CLUSTERS[name], dem_h=GROUND - 0.4)
    meshes = (mesh.ribbon_meshes(rb, c["s"], FRAME, cut=b.cut, edge_break=b.edge_break) + b.meshes
              + mesh.terrain_meshes(rb, 150.0, flat(GROUND - 0.4), FRAME, extra=b.footprint))
    box = shapely.box(0, 0, 1, 1)
    checks = [validate.JunctionCheck(st["name"], box, box, stub_check(st, c, sec)) for st in plan]
    rep = validate.Report()
    validate.stub_checks(rep, "main", kn5_nodes(meshes), checks)
    assert rep.failed == [] and rep.warnings == [] and len(rep.passed) == 4
    assert all("2 side-road stubs" in line for line in rep.passed)


# -- a stub cut short, and leaving out a faulty stub as built ----------------------------------------------------------

def test_a_stub_cut_short_keeps_its_throat_in_its_outline_whatever_the_rounding():
    # Lyell Highway through Queenstown (Nov 2026): a side road cut short where it met another stub had its outline
    # rebuilt from its rows as rounded for stubs.json. They missed the throat by 0.3 mm, the union came out in two
    # pieces, and the outline kept the carriageway alone: the validator's samples in the throat found no road, and the
    # closure's tape stood off the stub. Here the rows as written are pushed 3 mm along the stub, as rounding can.
    c, sec = road()
    m = stubs._Mainline(c, sec)
    cand, _ = stubs._candidate(junction(300.0, 77.6), m, flat(), 1.0)
    rows = cand.record["rows"]
    hd = np.asarray(rows["heading"])
    rows["xy"] = (np.asarray(rows["xy"]) + 0.003 * np.column_stack([np.cos(hd), np.sin(hd)])).tolist()
    cut = stubs._clip(cand, 40)
    outline = shapely.Polygon(cut.record["outline"])
    assert outline.buffer(0.01).contains(cut.throat)
    assert cut.record["ends"] == "clipped" and len(cut.record["rows"]["d"]) == cut.first + 40
    assert outline.area == pytest.approx(cut.throat.area + 39 * 2 * cut.half, rel=0.02)


def test_a_paved_outline_closes_a_hairline_gap_and_never_drops_a_part():
    throat = shapely.box(0.0, 0.0, 6.0, 5.0)
    rows = np.column_stack([np.full(21, 3.0), 5.0003 + np.arange(21.0)])  # 0.3 mm past the throat's edge
    nrm = np.tile([-1.0, 0.0], (21, 1))
    outline = stubs._paved_outline(throat, rows, nrm, 2.9)
    assert outline.geom_type == "Polygon" and outline.area == pytest.approx(30.0 + 20 * 5.8, abs=0.1)
    assert stubs._paved_outline(throat, rows + [0.0, 1.0], nrm, 2.9) is None  # a real gap: no outline, no stub


def test_a_stub_cut_short_by_another_keeps_its_whole_paved_area_and_centreline():
    c, sec = road()
    hook = [[345.0, 0.0], [340.0, 30.0], [325.0, 45.0], [305.0, 50.0], [290.0, 50.0]]
    js = [junction(300.0, 90.0, jid=0, highway="tertiary", closure="major"),
          {**junction(345.0, 80.0, jid=1), "line": hook, "length_m": 90.0}]
    p = stubs.plan(js, c, sec, flat())
    (a, b) = p["stubs"]
    assert b["ends"] == "clipped" and b["length_m"] < 85
    for st in (a, b):
        outline = shapely.Polygon(st["outline"])
        assert outline.buffer(0.05).contains(shapely.MultiPoint(st["rows"]["xy"]))
        assert outline.buffer(0.05).contains(shapely.MultiPoint([q[:2] for f in st["flares"].values()
                                                                 for q in f["points"]]))


def test_a_bend_tighter_than_the_road_is_wide_doesnt_stop_the_plan():
    # A route crossing a divided road's median through a 9.6 m gap to come back down the other carriageway (Nov 2026):
    # smoothed, it turns at 2.5 m radius, the road's inside edge folds over itself, and the road's outline GEOS was
    # asked to overlay with the throat of the side road opposite raised a TopologyException that failed the build.
    line = cl.smooth(np.array([[0.0, 0.0], [300.0, 0.0], [300.0, -9.6], [270.0, -9.6]]))
    n = len(line.s)
    c = {"s": line.s, "xy": line.xy, "heading": line.heading, "curvature": line.curvature, "z": np.full(n, GROUND),
         "grade": np.zeros(n)}
    sec = {"half_left": np.full(n, 3.0), "half_right": np.full(n, 3.0), "slope_left": np.full(n, CROWN),
           "slope_right": np.full(n, CROWN), "style": np.zeros(n, np.int8)}
    assert 1 / np.abs(line.curvature).max() < 3.0
    at = float(line.s[np.argmin(np.hypot(*(line.xy - [300.0, 0.0]).T))])
    p = stubs.plan([{**junction(at, 90.0), "xy": [300.0, 0.0], "line": [[300.0, d] for d in np.linspace(0, 100, 21)]}],
                   c, sec, flat())
    assert len(p["stubs"]) + len(p["skipped"]) == 1


def test_geometry_geos_cant_work_with_leaves_the_stub_out_not_the_build(monkeypatch):
    def broken(*args, **kwargs):
        raise shapely.errors.GEOSException("TopologyException: side location conflict")

    monkeypatch.setattr(stubs, "_candidate", broken)
    p, st = plan_one(junction(300.0, 90.0))
    assert st is None and p["skipped"] == [{"junction": 0, "name": "Side Road 0", "reason": "geometry"}]


def test_faults_find_a_stub_whose_outline_misses_its_throat_and_a_closure_off_its_stub():
    c, sec, plan, rb, b = built([junction(300.0, 90.0)], dem_h=GROUND - 0.4)
    ground = (mesh.ribbon_meshes(rb, c["s"], FRAME, cut=b.cut, edge_break=b.edge_break) + b.meshes
              + mesh.terrain_meshes(rb, 150.0, flat(GROUND - 0.4), FRAME, extra=b.footprint))
    assert stubs.faults(plan, ground, [], c, sec, FRAME) == {}
    (st,) = plan
    first = int(st["ribbon_from_m"])
    xy, n, w = np.asarray(st["rows"]["xy"])[first:], cl_normals(st)[first:], st["width_m"] / 2
    broken = {**st, "outline": np.vstack([xy + w * n, (xy - w * n)[::-1]]).round(2).tolist()}  # the carriageway alone
    found = stubs.faults([broken], ground, [], c, sec, FRAME)
    assert "not_drawn" in found[0] and "seam" in found[0]
    stray = mesh.soup_meshes("CLOSURE_000_TAPE", "closure", [(np.array([[400.0, 60.0, 11.0], [401.0, 60.0, 11.0],
                                                                       [400.0, 61.0, 11.0]]), np.zeros((3, 2)),
                                                              np.array([[0, 1, 2]]))], FRAME)
    on_stub = mesh.soup_meshes("CLOSURE_000_TAPE", "closure", [(np.array([[299.0, 20.0, 11.0], [301.0, 20.0, 11.0],
                                                                         [300.0, 21.0, 11.0]]), np.zeros((3, 2)),
                                                                np.array([[0, 1, 2]]))], FRAME)
    assert stubs.faults(plan, ground, on_stub, c, sec, FRAME) == {}
    assert stubs.faults(plan, ground, stray, c, sec, FRAME) == {0: ["closure_off"]}


def cl_normals(st):
    hd = np.asarray(st["rows"]["heading"])
    return np.column_stack([-np.sin(hd), np.cos(hd)])


def test_settle_leaves_out_a_faulty_stub_and_builds_again_without_it():
    plan = [{"junction": k, "name": f"Road {k}", "station_m": 100.0 * k} for k in (1, 2, 3)]
    builds = []

    def build(sts):
        builds.append([s["junction"] for s in sts])
        return builds[-1]

    kept, result, dropped = stubs.settle(plan, build, lambda sts, r: {2: ["seam"]} if 2 in r else {})
    assert [s["junction"] for s in kept] == [1, 3] and result == [1, 3] and builds == [[1, 2, 3], [1, 3]]
    assert dropped == [{"junction": 2, "name": "Road 2", "reason": "build_check", "faults": ["seam"]}]
    # A check that never comes clean: after the last rebuild every stub goes, and the build has none.
    builds.clear()
    kept, result, dropped = stubs.settle(plan, build, lambda sts, r: {r[0]: ["hole"]} if r else {}, rebuilds=1)
    assert kept == [] and result == [] and builds[-1] == []
    assert sorted(d["junction"] for d in dropped) == [1, 2, 3]
    assert stubs.settle([], build, lambda sts, r: {1: ["x"]})[0] == []


def test_the_later_stages_read_the_stubs_as_built(tmp_path):
    from mapcreator.pipeline import mesh_stage

    work = WorkDir(tmp_path / "work")
    work.write_json(route_stage.STAGE, route_stage.JUNCTIONS, {"version": 1, "junctions": [junction(300.0, 90.0)]})
    work.write_json(section_stage.STAGE, section_stage.STUBS, {"version": 1, "stubs": [{"junction": 0}, {"junction": 1}],
                                                               "skipped": []})
    job = Job(track_id="t", waypoints=HOBART)
    assert [s["junction"] for s in mesh_stage.built_stubs(work, job)] == [0, 1]  # before the mesh stage
    work.write_json(mesh_stage.STAGE, mesh_stage.STUBS, {"version": 1, "stubs": [{"junction": 0}], "skipped": [
        {"junction": 1, "name": None, "reason": "build_check", "faults": ["seam"]}]})
    assert [s["junction"] for s in mesh_stage.built_stubs(work, job)] == [0]
    assert mesh_stage.built_stubs(work, Job(track_id="t", waypoints=HOBART, junctions="none")) == []


# -- the section stage, and `junctions: none` --------------------------------------------------------------------------

HOBART = [{"lon": 147.301, "lat": -42.8001}, {"lon": 147.319, "lat": -42.7999}]


class _Dem:
    resolution_m = 2.0

    def load_corridor(self, xy, m):
        return 1

    def sample(self, x, y):
        return np.full(np.shape(x), GROUND + 0.5)


class _Region:
    epsg = 28355

    def elevation(self, settings):
        return _Dem()


def _work(tmp_path, junction_list):
    work = WorkDir(tmp_path / "work")
    c, _ = road()
    np.savez_compressed(work.stage("02_profile") / "centreline.npz", run=np.zeros(len(c["s"]), np.int64), **c)
    work.write_json(route_stage.STAGE, "runs.json", [{"tags": {"highway": "secondary", "surface": "asphalt"}}])
    work.write_json(route_stage.STAGE, route_stage.JUNCTIONS, {"version": 1, "junctions": junction_list})
    return work


def test_the_section_stage_plans_stubs_and_none_leaves_the_section_and_the_ai_line_byte_for_byte(tmp_path,
                                                                                                   monkeypatch):
    monkeypatch.setattr(section_stage, "job_region", lambda waypoints: _Region())
    settings = config.load()
    work = _work(tmp_path, [junction(300.0, 90.0), junction(700.0, -60.0, jid=1)])
    job = Job(track_id="t", waypoints=HOBART)
    out = section_stage.run(job, settings, work)
    assert out["junction_stubs"] == {"stubs": 2, "skipped": {}}
    doc = work.read_json(section_stage.STAGE, section_stage.STUBS)
    assert doc["version"] == stubs.FORMAT_VERSION and doc["crs"] == "EPSG:28355"
    assert [s["junction"] for s in section_stage.stubs(work, job)] == [0, 1]
    with_stubs = dict(np.load(work.root / section_stage.STAGE / "section.npz"))
    none = Job(track_id="t", waypoints=HOBART, junctions="none")
    assert section_stage.stubs(work, none) == []  # later stages ignore the plan
    out = section_stage.run(none, settings, work)
    assert "junction_stubs" not in out and not (work.root / section_stage.STAGE / section_stage.STUBS).exists()
    without = dict(np.load(work.root / section_stage.STAGE / "section.npz"))
    assert with_stubs.keys() == without.keys() and all(np.array_equal(with_stubs[k], without[k]) for k in with_stubs)
    # The AI line and its hints come from the centreline and the section alone, so they're the same bytes.
    c = road()[0]
    files = []
    for sec in (with_stubs, without):
        rm = RoadModel.from_arrays(c["s"], c["xy"], c["z"], c["heading"], c["curvature"], c["grade"],
                                   sec["half_left"], sec["half_right"], sec["slope_left"], sec["slope_right"], False)
        path = tmp_path / f"fast_lane_{len(files)}.ai"
        ai_line.write(path, ai_line.build(rm, FRAME, end_short_m=40.0))
        files.append(path.read_bytes())
    assert files[0] == files[1]


def test_without_junctions_the_section_stage_writes_no_plan_and_removes_a_stale_one(tmp_path, monkeypatch):
    monkeypatch.setattr(section_stage, "job_region", lambda waypoints: _Region())
    work = _work(tmp_path, [])
    (work.root / section_stage.STAGE).mkdir(parents=True, exist_ok=True)
    (work.root / section_stage.STAGE / section_stage.STUBS).write_text(json.dumps({"stubs": [{"junction": 9}]}))
    job = Job(track_id="t", waypoints=HOBART)
    section_stage.run(job, config.load(), work)
    assert not (work.root / section_stage.STAGE / section_stage.STUBS).exists()
    assert section_stage.stubs(work, job) == [] and stubs.plan([], *road(), flat())["stubs"] == []


# -- the throat's texture and the road's normals ------------------------------------------------------------------------

def _throat_uv_error(js, monkeypatch):
    """The share of a stub's throat's area whose texture is mapped more than a quarter of its band off, and the
    largest error, in bands: where a triangle crosses a fold of the mirrored texture (`stubs._throat_uv`)."""
    rec = {}
    tri_of, uv_of = stubs._triangulate, stubs._throat_uv

    def tri_(b, i, keep=False):
        rec["tri"] = tri_of(b, i, keep)
        return rec["tri"]

    def uv_(pts, leg):
        rec["pts"], rec["leg"] = pts, leg
        return uv_of(pts, leg)

    monkeypatch.setattr(stubs, "_triangulate", tri_)
    monkeypatch.setattr(stubs, "_throat_uv", uv_)
    built(js, dem_h=GROUND + 1.0)
    pts, tri, leg = rec["pts"], rec["tri"], rec["leg"]
    uv = uv_of(pts, leg)
    w = np.array([[a, b, 1 - a - b] for a in np.linspace(0, 1, 7) for b in np.linspace(0, 1, 7) if a + b <= 1])
    p = np.einsum("sk,tkd->tsd", w, pts[tri])
    u = np.einsum("sk,tk->ts", w, uv[tri][:, :, 0])
    true = uv_of(p.reshape(-1, 2), leg)[:, 0].reshape(u.shape)
    u0, u1 = stubs.THROAT_U[leg.material]
    err = np.abs(u - true).max(axis=1) / (u1 - u0)
    q = pts[tri]
    d1, d2 = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
    area = 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    return float(area[err > 0.3].sum() / area.sum()), float(err.max())


@pytest.mark.parametrize("js", [[junction(300.0, 90.0)], [junction(300.0, 45.0)], converging_arms()],
                         ids=["square", "skewed", "pair"])
def test_the_throat_s_texture_isn_t_squashed_across_its_folds(js, monkeypatch):
    """Triangles across a fold of the throat's mirrored texture squash and mirror it: 40-60% of a throat's area was
    streaked so before points were put along the folds (`stubs._fold_points`)."""
    share, worst = _throat_uv_error(js, monkeypatch)
    assert share < 0.05 and worst < 0.4


@pytest.mark.parametrize("js", [[junction(300.0, 45.0)], converging_arms()], ids=["skewed", "pair"])
def test_the_throat_and_the_road_share_their_normals_across_the_mouth(js):
    """Each mesh's normals come from its own triangles; on a slope they differed by up to 6 degrees across the
    mouth, a line of another tone in the sun (`mesh.share_road_normals`)."""
    c, sec, plan, rb, b = built(js, dem_h=GROUND + 2.0)
    main = mesh.ribbon_meshes(rb, c["s"], FRAME, skirt=True, cut=b.cut, edge_break=b.edge_break)

    def worst():
        roads = [m for m in main if m.name.startswith("1ROAD")]
        pos, nrm = np.vstack([m.positions for m in roads]), np.vstack([m.normals for m in roads])
        tree = __import__("scipy.spatial", fromlist=["cKDTree"]).cKDTree(pos)
        out = []
        for m in b.meshes:
            if m.name.startswith("1ROAD"):
                d, i = tree.query(m.positions)
                hit = d < 1e-3
                out += np.degrees(np.arccos(np.clip((m.normals[hit] * nrm[i[hit]]).sum(1), -1, 1))).tolist()
        assert len(out) > 10
        return max(out)

    assert worst() > 1.0
    assert mesh.share_road_normals(main + b.meshes) > 0
    assert worst() < 0.1
    every = np.vstack([m.normals for m in main + b.meshes])
    assert np.allclose(np.linalg.norm(every, axis=1), 1.0, atol=1e-4)


def test_a_ribbon_geos_cannot_union_still_has_a_body(monkeypatch):
    """21 Dec 2026, in production: `TopologyException: side location conflict` from one stub failed the build."""
    from types import SimpleNamespace

    s = np.linspace(0.0, 1.5 * math.pi, 30)
    xy = 2.0 * np.column_stack([np.cos(s), np.sin(s)])  # tighter than the ribbon is wide: its quads cross themselves
    cand = SimpleNamespace(half=3.0, rows_xy=xy, rows_n=np.column_stack([np.cos(s), np.sin(s)]))

    def refuse(*a, **k):
        raise shapely.errors.GEOSException("TopologyException: side location conflict")

    monkeypatch.setattr(shapely, "unary_union", refuse)
    body = stubs._body_poly(cand)
    assert body.is_valid and body.contains(shapely.MultiPoint(xy))


def test_ribbons_geos_cannot_intersect_are_still_compared(monkeypatch):
    """23 Dec 2026, a Melbourne route: the same exception from comparing two ribbons whose mouths share rows."""
    bow = shapely.polygons([[(0, 0), (4, 4), (4, 0), (0, 4)], [(10, 0), (14, 0), (14, 4), (10, 4)]])  # one crossed
    other = shapely.box(3, 0, 6, 4)
    real = shapely.intersection

    def refuse(a, b, grid_size=None, **k):
        if grid_size is None:
            raise shapely.errors.GEOSException("TopologyException: side location conflict")
        return real(a, b, grid_size=grid_size, **k)

    monkeypatch.setattr(shapely, "intersection", refuse)
    assert stubs._overlapping(bow, other).tolist() == [True, False]


def test_a_piece_with_no_triangles_makes_no_mesh():
    """27 Dec 2026, a Canberra route: a roundabout exit's verge cut to nothing, and a KN5 takes no empty mesh."""
    corners = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
    nothing = (corners, corners[:, :2], np.empty((0, 3), int))
    assert mesh.soup_meshes("1GRASS_J", "grass", [nothing, nothing], FRAME) == []
    both = mesh.soup_meshes("1GRASS_J", "grass", [nothing, (corners, corners[:, :2], np.array([[0, 1, 2]]))], FRAME)
    assert [len(m.triangles) for m in both] == [1]


def test_a_side_road_is_fitted_against_the_kept_ones_near_it_alone():
    """Joining all of a city road's thousand for each new one took minutes; the ones left out can't touch it."""
    def stub(x, y, turn=0.0):
        t = np.array([math.sin(turn), math.cos(turn)])
        rows = np.array([x, y]) + np.arange(4.0, 21.0)[:, None] * t
        k = stubs._Candidate({}, (), shapely.box(x - 6, y, x + 6, y + 5), rows, np.tile([-t[1], t[0]], (len(rows), 1)), 3.0, 4)
        k.body = stubs._body_poly(k)
        return k

    rng = np.random.default_rng(3)
    kept = [stub(*rng.uniform(0, 400, 2), rng.uniform(0, 6)) for _ in range(300)]
    apart = 0
    for _ in range(30):
        new = stub(*rng.uniform(0, 400, 2), rng.uniform(0, 6))
        near = stubs._beside([new], kept)
        assert [k for k in kept if any(k is n for n in near)] == near  # in the order they were kept
        reach = shapely.union_all([new.throat.buffer(mesh.VERGE_M), *stubs._body(new)])
        for k in kept:
            if all(k is not n for n in near):
                assert not reach.intersects(shapely.union(k.throat.buffer(mesh.VERGE_M), k.body))
                apart += 1
    assert apart > 8000 and stubs._beside([kept[0]], []) == []
