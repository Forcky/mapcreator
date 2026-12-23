"""A ramp running beside a road under the route's bridge, merging into it (`core.crossing_roads`, `_merges`): the two
drawn as one surface with the ramp's taper, painted gore and nose (`core.ramps`), instead of the major road alone; and
drawn as before, the ramp left out, where that can't be built.

The geometry is the Kingston Bypass's northbound carriageway and its on-ramp from Summerleas Road under Summerleas
Road's bridge (OpenStreetMap, ODbL; EPSG:28355 less 524640 E, 5241887 N, to the decimetre): the ramp runs 3.5 m beside
the carriageway under the bridge, joins it 145 m on, and parts from it 90 m back."""

import math

import numpy as np
import pytest
import shapely

from mapcreator.core import crossing_roads as cr
from mapcreator.core import mesh, ramps, section, validate
from mapcreator.core.scene import LocalFrame

FRAME = LocalFrame(0.0, 0.0, 0.0)
RAMP = np.array([[-124.6, -19.0], [-124.6, -22.2], [-123.4, -28.4], [-120.8, -34.0], [-117.8, -39.0], [-113.7, -43.2],
                 [-108.5, -46.8], [-102.0, -49.5], [-94.3, -51.0], [-86.6, -50.7], [-79.2, -48.6], [-73.0, -45.2],
                 [-54.4, -31.0], [-10.7, 3.2], [9.1, 18.7], [72.6, 68.9], [104.2, 91.1], [108.4, 94.3]])
MAIN = np.array([[-123.0, -92.8], [-95.8, -69.8], [-38.5, -23.3], [-6.7, 1.9], [11.9, 16.7], [73.0, 65.6],
                 [104.2, 91.1], [110.3, 95.8]])
OTHER = np.array([[130.1, 91.8], [102.0, 67.6], [59.4, 32.1], [24.0, 1.1], [15.8, -5.3], [-102.1, -98.0]])
HALF = 3.2
GROUND = 33.0
ROAD_Z = 40.0


def route():
    """Summerleas Road over the bypass: straight west-north-west through the origin, its deck 7 m over the ground for
    30 m either side of the crossing."""
    u = np.array([-0.95, 0.31]) / math.hypot(-0.95, 0.31)
    n = 1001
    s = np.arange(n, dtype=float)
    c = {"s": s, "xy": np.outer(s - 500.0, u), "heading": np.full(n, math.atan2(u[1], u[0])),
         "curvature": np.zeros(n), "z": np.full(n, ROAD_Z), "grade": np.zeros(n),
         "z_raw": np.where(np.abs(s - 500.0) < 30.0, GROUND, ROAD_Z)}
    sec = {"half_left": np.full(n, HALF), "half_right": np.full(n, HALF), "slope_left": np.full(n, section.CROWN),
           "slope_right": np.full(n, section.CROWN), "style": np.zeros(n, np.int8)}
    return c, sec


def under(cid, line, highway, tags, way_id, name=None):
    """A crossings.json record for a road under the route's bridge along `line`."""
    c, _ = route()
    rl = shapely.LineString(c["xy"])
    ln = shapely.LineString(line)
    hit = ln.intersection(rl)
    at = float(ln.project(hit))
    return {"id": cid, "at_m": float(rl.project(hit)), "xy": list(hit.coords[0]), "relation": "under",
            "angle_deg": 56.0, "way_id": way_id, "highway": highway, "name": name, "level": 0.0, "bridge": False,
            "tunnel": False, "tags": {"highway": highway, **tags}, "line": line.tolist(), "line_at_m": at,
            "route": {"way_id": 1, "level": 1.0, "bridge": True, "tunnel": False},
            "road": {"line": line.tolist(), "at_m": at, "ends": ["length", "length"],
                     "ways": [{"way_id": way_id, "from_m": 0.0, "to_m": ln.length, "bridge": False, "tunnel": False,
                               "level": 0.0, "highway": highway}]}}


ONE_LANE = {"lanes": "1", "oneway": "yes", "maxspeed": "80"}


def crossings(ramp=RAMP, ramp_tags=ONE_LANE, ramp_highway="trunk_link"):
    return [under(2, ramp, ramp_highway, ramp_tags, 20),
            under(3, MAIN, "trunk", ONE_LANE, 30, "Southern Outlet"),
            under(4, OTHER, "trunk", {"lanes": "2", "oneway": "yes", "maxspeed": "80"}, 40, "Southern Outlet")]


def flat(x, y):
    return np.full(np.shape(x), GROUND, float)


def plan(found=None):
    c, sec = route()
    return cr.plan(crossings() if found is None else found, c, sec, flat), c, sec


def ground(c, sec, open_deck=True):
    """The route's ground, with its span over the bypass open (stage 1's open deck) or as an embankment."""
    rb = mesh.build_ribbon(c["xy"], c["z"], c["heading"], c["curvature"], sec["half_left"], sec["half_right"],
                           sec["slope_left"], sec["slope_right"], flat)
    taken = shapely.Polygon(mesh._outline(rb)[0]).buffer(0)
    if open_deck:
        taken = taken.difference(shapely.LineString(c["xy"][460:541]).buffer(30.0, cap_style="flat"))
    return rb, taken


def test_a_ramp_beside_a_road_under_the_bridge_is_planned_as_a_slip_ramp_merging_into_it():
    p, _, _ = plan()
    (m,) = p["merges"]
    assert (m["kind"], m["road"], m["crossing"], m["gore"]["paint"]) == ("merge", 1, 2, "chevrons")
    assert m["gore"]["spacing_m"] == 12.0  # 80 km/h
    # The taper runs from where the ramp joins the road back to where its inner edge leaves it, then the gore to the
    # nose, then the island: ordered along the road, which runs the other way.
    t = m["taper"]
    assert t["from_m"] > t["split_m"] > t["nose_m"] > m["island"]["to_m"]
    assert t["from_m"] - t["split_m"] > 150.0  # the ramp's lane runs on beside the road all the way under the bridge
    assert len(m["gore"]["polygons"]) >= 2
    # The ramp's own record goes: the merge holds it, to draw as before should the merge not build.
    assert [r["highway"] for r in p["roads"]] == ["trunk", "trunk"]
    assert m["replaces"]["highway"] == "trunk_link"
    # The major road is drawn on over the whole mouth, its rows a metre apart, the ramp's rows on them.
    main = next(r for r in p["roads"] if r.get("merges"))
    ss = np.asarray(main["rows"]["s"])
    assert np.diff(ss) == pytest.approx(1.0)
    lo, hi = m["mouth"]["rows"]
    assert lo >= cr.MERGE_CARRY_M - 1 and hi <= len(ss) - 1  # its line ends 9 m past the join here
    assert main["length_m"] > 200.0
    assert cr.summary(p)["merges"] == 1


def test_a_merge_is_built_as_one_surface_with_its_gore_and_nose_and_no_hole_round_it():
    p, c, sec = plan()
    rb, taken = ground(c, sec)
    b = cr.build(p, taken, FRAME, flat, skirt=True, others_xy=c["xy"])
    assert b.merged == [cr.MERGE_ID_BASE] and b.unmerged == {}
    names = {m.name for m in b.meshes}
    assert {"1ROAD_XM0_G", "1GRASS_XM0_I", "1ROAD_XM0_000"} <= names
    # The ramp isn't drawn on its own too.
    assert not any(piece["road"] == 0 for piece in b.pieces)
    # The road's verge and skirt are cut across the ramp's mouth, on the ramp's side only.
    cuts = [x for x in b.cuts if x is not None]
    (m,) = p["merges"]
    side = "L" if m["side"] == "left" else "R"
    assert cuts[0][side].sum() > 200 and not cuts[0]["L" if side == "R" else "R"].any()
    fp = cr.footprint(None, b, len(c["s"]))
    assert len(fp.ribbon_cuts) == len(fp.ribbons) and len(fp.patches) == 3
    meshes = mesh.ribbon_meshes(rb, c["s"], FRAME) + b.meshes + mesh.terrain_meshes(rb, 150.0, flat, FRAME, extra=fp)
    tris = [np.asarray(x.positions, float)[x.triangles] for x in meshes
            if x.name[:1].isdigit() and any(k in x.name for k in ("ROAD", "GRASS"))]
    cover = validate._Cover(np.concatenate(tris))
    for centre in ((-10.7, 3.2), (50.0, 50.0), (-80.0, -50.0)):  # under the bridge, the taper, the nose
        g = np.arange(-30.0, 30.01, 0.5)
        gx, gy = np.meshgrid(centre[0] + g, centre[1] + g)
        pts = FRAME.to_ac(gx.ravel(), gy.ravel(), np.zeros(gx.size))[:, [0, 2]]
        assert int(np.isnan(cover.top(pts)).sum()) == 0, centre
    # The gore is painted on the throat: triangles on the white of the road texture's edge line.
    (throat,) = [x for x in b.meshes if x.name == "1ROAD_XM0_G"]
    u = np.asarray(throat.uvs, float)[:, 0][throat.triangles]
    assert (np.ptp(u, axis=1) < 1e-9).any()
    built = cr.as_built(p, b)
    assert len(built["merges"]) == 1 and built["merges_unbuilt"] == []
    assert any("drawn merging with the road beside it" in w for w in cr.warnings(p, built))
    assert cr.zone(p, 1.0).contains(shapely.Point(-80.0, -50.0))  # trees keep off its nose


def _carried_on(line, by=80.0):
    """`line` run on straight `by` past either end."""
    a = (line[0] - line[1]) / np.hypot(*(line[0] - line[1]))
    b = (line[-1] - line[-2]) / np.hypot(*(line[-1] - line[-2]))
    return np.vstack([line[0] + a * by, line, line[-1] + b * by])


def test_the_road_a_ramp_merges_beside_is_drawn_on_past_its_mouth_both_ends_where_its_line_runs_on():
    """Not ending in plain view a few metres past the nose island or the join (in game, Dec 2026: the Southern
    Outlet ended square in the grass 10-15 m past the nose, seen from Summerleas Road's bridge)."""
    found = crossings()
    found[1] = under(3, _carried_on(MAIN), "trunk", ONE_LANE, 30, "Southern Outlet")
    c, sec = route()
    p = cr.plan(found, c, sec, flat)
    (m,) = p["merges"]
    main = next(r for r in p["roads"] if r.get("merges"))
    ss = np.asarray(main["rows"]["s"])
    lo, hi = m["mouth"]["rows"]
    assert lo >= cr.MERGE_CARRY_M - 1 and len(ss) - 1 - hi >= cr.MERGE_CARRY_M - 1
    # And on to VIEW_REACH_M from the crossing, or its line's end.
    ends = np.asarray(main["rows"]["xy"])[[0, -1]]
    whole = _carried_on(MAIN)[[0, -1]]
    for p_end, line_end in zip(ends, whole):
        assert np.hypot(*(p_end - line_end)) < 2.0 or np.hypot(*p_end) > cr.VIEW_REACH_M - 5.0
    # The other carriageway beside it too, both drawn.
    other = next(r for r in p["roads"] if r["way_id"] == 40)
    assert other["length_m"] > 200.0
    rb, taken = ground(c, sec)
    b = cr.build(p, taken, FRAME, flat, skirt=True, others_xy=c["xy"])
    assert b.merged == [cr.MERGE_ID_BASE] and b.unmerged == {}
    (piece,) = [x for x in b.pieces if x["road"] == main["id"]]
    faded = sum(abs(float(f["s"][-1] - f["s"][0])) for f in b.fades if f["road"] == main["id"])
    assert faded > 100.0  # both ends fade into the ground, clear of the mouth
    assert piece["length_m"] + faded == pytest.approx(main["length_m"], abs=1.0)  # drawn whole, past both ends


def test_the_road_carried_on_past_a_mouth_stops_short_of_another_road_s_ground():
    found = crossings()
    found[1] = under(3, _carried_on(MAIN), "trunk", ONE_LANE, 30, "Southern Outlet")
    c, sec = route()
    free = cr.plan(found, c, sec, flat)
    main = next(r for r in free["roads"] if r.get("merges"))
    full = len(main["rows"]["s"]) - 1 - free["merges"][0]["mouth"]["rows"][1]
    end = np.asarray(main["rows"]["xy"])[-1]  # well past the join: put a side road's stub across it, 20 m back
    d = np.asarray(main["rows"]["xy"])[-1] - np.asarray(main["rows"]["xy"])[-2]
    d /= np.hypot(*d)
    stub = shapely.Point(end - d * 20.0).buffer(6.0)
    p = cr.plan(found, c, sec, flat, keep_off=[np.asarray(stub.exterior.coords)[:-1]])
    (m,) = p["merges"]
    held = next(r for r in p["roads"] if r.get("merges"))
    _, hi = m["mouth"]["rows"]
    tail = len(held["rows"]["s"]) - 1 - hi
    assert cr.MERGE_PAD_ROWS <= tail < full - 15
    # Its last row's section, road, verge and skirt, stops short of the stub's ground, as the mesh stage asks.
    assert shapely.Point(held["rows"]["xy"][-1]).distance(stub) >= cr.ROW_M / 2 + cr.CLEAR_M


def test_a_merge_the_road_beside_it_isn_t_drawn_whole_for_is_drawn_as_before():
    """Under an embankment the major road stops short of it either side: no room for the mouth, so the ramp is left
    out beside it, as it was before merges."""
    p, c, sec = plan()
    _, taken = ground(c, sec, open_deck=False)
    b = cr.build(p, taken, FRAME, flat, skirt=True, others_xy=c["xy"])
    assert b.merged == [] and b.unmerged == {cr.MERGE_ID_BASE: "the road it runs beside isn't drawn whole"}
    gone = [k for k in b.left_out if k["highway"] == "trunk_link"]
    assert gone and gone[0]["why"] == "it runs too close beside another road drawn there"
    assert not any("_XM" in x.name for x in b.meshes)
    built = cr.as_built(p, b)
    assert built["merges"] == [] and built["merges_unbuilt"][0]["why"] == "the road it runs beside isn't drawn whole"


def test_a_ramp_that_never_joins_the_road_or_isn_t_a_link_isn_t_merged():
    # Beside the road under the bridge but never running onto it: no join, so drawn as before (the major one kept).
    apart = RAMP[:-3]
    p, _, _ = plan(crossings(ramp=apart))
    assert p["merges"] == [] and {r["highway"] for r in p["roads"]} == {"trunk", "trunk_link"}
    # A road of another class beside it is two roads, not a ramp.
    p, _, _ = plan(crossings(ramp_highway="secondary"))
    assert p["merges"] == []


def test_a_ramp_s_kind_follows_its_oneway_and_which_end_joins_the_road():
    assert cr._ramp_kind({"tags": {"oneway": "yes"}}, 1) == "merge"
    assert cr._ramp_kind({"tags": {"oneway": "yes"}}, -1) == "diverge"
    assert cr._ramp_kind({"tags": {"oneway": "-1"}}, 1) == "diverge"
    assert cr._ramp_kind({"tags": {}}, 1) == "two_way"
    # Running the ramp's line the other way round makes the same ramp a diverge: chevrons pointing the other way.
    p, _, _ = plan(crossings(ramp=RAMP[::-1].copy()))
    (m,) = p["merges"]
    assert m["kind"] == "diverge" and m["gore"]["paint"] == "chevrons"




def test_a_taper_s_verge_running_into_the_route_s_ground_is_left_out_the_terrain_meeting_the_throat():
    """Beside the route's bridge's abutment the taper's verge can reach the route's own ground (Summerleas Road, 14 Dec
    2026: 1.9 m² of it): the merge is built without that verge, rather than not at all."""
    p, c, sec = plan()
    rb, taken = ground(c, sec)
    (m,) = p["merges"]
    outer = np.asarray(m["outer"], float)[:, :2]
    mid = outer[len(outer) // 2]
    # A patch of the route's ground 1 m beyond the throat's outer edge there, inside the taper's verge.
    main = np.asarray(next(r for r in p["roads"] if r.get("merges"))["rows"]["xy"], float)
    away = mid - main[np.argmin(np.hypot(*(main - mid).T))]
    away /= np.hypot(*away)
    blob = shapely.Point(mid + away * 1.5).buffer(0.6)
    assert not blob.intersects(shapely.Polygon(m["outline"]))
    b = cr.build(p, taken.union(blob), FRAME, flat, skirt=True, others_xy=c["xy"])
    assert b.merged == [cr.MERGE_ID_BASE], b.unmerged
    assert b.stats["taper_verge_left_out"] == [cr.MERGE_ID_BASE]
    fp = cr.footprint(None, b, len(c["s"]))
    assert len(fp.patches) == 2  # the throat and the nose island
    meshes = mesh.ribbon_meshes(rb, c["s"], FRAME) + b.meshes + mesh.terrain_meshes(rb, 150.0, flat, FRAME, extra=fp)
    tris = [np.asarray(x.positions, float)[x.triangles] for x in meshes
            if x.name[:1].isdigit() and any(k in x.name for k in ("ROAD", "GRASS"))]
    cover = validate._Cover(np.concatenate(tris))
    g = np.arange(-20.0, 20.01, 0.5)
    gx, gy = np.meshgrid(mid[0] + g, mid[1] + g)
    pts = FRAME.to_ac(gx.ravel(), gy.ravel(), np.zeros(gx.size))[:, [0, 2]]
    inside = shapely.contains_xy(blob, gx.ravel(), gy.ravel())
    assert int(np.isnan(cover.top(pts[~inside])).sum()) == 0
