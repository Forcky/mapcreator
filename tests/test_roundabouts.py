"""Roundabouts the route drives (`core.roundabouts`): the ring recorded in the order it's driven, the rest of it drawn
and joined to the road at both ends, its island, its exits closed, the road's verge and edge line at the island, the
checks that leave a faulty ring out whole, and the preview's warning for a small ring."""

import json

import httpx
import numpy as np
import pytest
import shapely
from pyproj import Transformer

from mapcreator.core import centreline as cl
from mapcreator.core import junctions, mesh, roundabouts, section, stubs, textures, validate
from mapcreator.core.scene import LocalFrame
from mapcreator.job import Waypoint
from mapcreator.providers.osm import graph
from mapcreator.service.routing import GraphHopperRouter

IDENT = Transformer.from_crs(4326, 4326, always_xy=True)  # the test networks are drawn in metres
FRAME = LocalFrame(0.0, 0.0, 0.0)
GROUND = 10.0
HALF = 3.2


def ring_network(radius=30.0, step_deg=15.0, oneway=True, back_to_ring=False, ring_off_route=False):
    """A secondary road from the west (x 0 to 450) into a ring of `radius` round (450 + radius, 0), driven clockwise,
    and on east from its eastern node; a tertiary road north from its top node (on the route's arc) and a residential
    road south from its bottom node (on the rest of the ring). `back_to_ring`: a road from the east road's node 100 m
    past the ring back to the ring's bottom node. `ring_off_route`: a second ring 60 m north of the west road at
    x = 200, reached by a side road."""
    cx = 450.0 + radius
    nodes, ways = {}, []
    west = [(x, 0.0) for x in np.arange(0.0, 450.0 - 1e-6, 50.0)]
    nodes |= {k: p for k, p in enumerate(west)}
    angles = np.radians(np.arange(180.0, -180.0, -step_deg))  # clockwise, from the west node
    ring_ids = [100 + k for k in range(len(angles))]
    nodes |= {i: (cx + radius * np.cos(t), radius * np.sin(t)) for i, t in zip(ring_ids, angles)}
    east = [(cx + radius + d, 0.0) for d in np.arange(50.0, 1000.0 - cx - radius + 1e-6, 50.0)]
    nodes |= {300 + k: p for k, p in enumerate(east)}
    ring_tags = {"highway": "secondary", "junction": "roundabout", **({"oneway": "yes"} if oneway else {})}
    ways.append((1, list(range(len(west))) + [ring_ids[0]], {"highway": "secondary"}))
    ways.append((2, ring_ids + [ring_ids[0]], ring_tags))
    i_east = ring_ids[int(round(180.0 / step_deg))]
    ways.append((3, [i_east] + [300 + k for k in range(len(east))], {"highway": "secondary"}))
    i_top, i_bottom = ring_ids[int(round(90.0 / step_deg))], ring_ids[int(round(270.0 / step_deg))]
    for k, y in enumerate((60.0, 120.0, 180.0)):
        nodes[500 + k] = (cx, radius + y)
        nodes[600 + k] = (cx, -radius - y)
    ways.append((4, [i_top, 500, 501, 502], {"highway": "tertiary", "name": "North Road"}))
    ways.append((5, [i_bottom, 600, 601, 602], {"highway": "residential", "name": "South Road"}))
    if back_to_ring:  # under 100 m long
        nodes[700] = (cx + radius + 10.0, -40.0)
        ways.append((6, [300, 700, i_bottom], {"highway": "unclassified", "name": "Back Lane"}))
    if ring_off_route:
        th = np.radians(np.arange(270.0, -90.0, -30.0))
        far = [800 + k for k in range(len(th))]
        nodes |= {i: (200.0 + 12 * np.cos(t), 72.0 + 12 * np.sin(t)) for i, t in zip(far, th)}
        nodes[900] = (200.0, 30.0)
        nodes[901] = (200.0 + 100.0, 72.0)
        ways.append((7, far + [far[0]], {"highway": "residential", "junction": "roundabout"}))
        ways.append((8, [4, 900, far[0]], {"highway": "residential", "name": "Ring Street"}))
        ways.append((9, [far[3], 901], {"highway": "residential", "name": "Far Street"}))
    els = [{"type": "node", "id": i, "lon": x, "lat": y} for i, (x, y) in nodes.items()]
    els += [{"type": "way", "id": w, "nodes": refs, "tags": tags} for w, refs, tags in ways]
    return graph.build({"elements": els}, IDENT)


def route_xy(g):
    return graph.route(g, np.array([[10.0, 0.0], [990.0, 0.0]])).xy


def arrays(xy):
    """The profile's and section's arrays for a route on flat ground: 6.4 m sealed, crown, no camber."""
    line = cl.smooth(xy)
    n = len(line.s)
    c = {"s": line.s, "xy": line.xy, "heading": line.heading, "curvature": line.curvature,
         "z": np.full(n, GROUND), "grade": np.zeros(n)}
    half = np.full(n, HALF)
    sec = {"half_left": half, "half_right": half, "slope_left": np.full(n, section.CROWN),
           "slope_right": np.full(n, section.CROWN), "style": np.zeros(n, np.int8)}
    return c, sec


def flat(x, y):
    return np.full(np.shape(x), GROUND)


def planned(radius=30.0, **kw):
    g = ring_network(radius, **kw)
    xy = route_xy(g)
    found = junctions.find(g, xy)
    c, sec = arrays(xy)
    return found, c, sec, roundabouts.plan(found["roundabouts"], c, sec, flat)


def built(radius=30.0):
    """The road, its stubs and the ring as the mesh stage builds them, with the terrain; and the checks."""
    found, c, sec, p = planned(radius)
    rings = p["roundabouts"]
    plan = stubs.plan(found["junctions"], c, sec, flat, avoid=roundabouts.avoid(rings))["stubs"]
    caps = stubs.mainline_caps(plan, c["xy"], c["heading"], extra=roundabouts.centres(rings))
    rb = mesh.build_ribbon(c["xy"], c["z"], c["heading"], c["curvature"], sec["half_left"], sec["half_right"],
                           sec["slope_left"], sec["slope_right"], flat, skirt_cap_l=caps[0], skirt_cap_r=caps[1])
    sb = stubs.build(plan, rb, c["s"], FRAME, flat, skirt=True,
                     main_xy=np.vstack([c["xy"], roundabouts.centres(rings)])) if plan else None
    ring = roundabouts.build(rings, rb, c["s"], FRAME, flat, skirt=True,
                             others=np.vstack([c["xy"]] + [stubs._centre(s) for s in plan]))
    cut = {k: ring.cut[k] | (sb.cut[k] if sb else False) for k in "LR"}
    edge_break = {k: ring.edge_break[k] | (sb.edge_break[k] if sb else False) for k in "LR"}
    meshes = mesh.ribbon_meshes(rb, c["s"], FRAME, cut=cut, edge_break=edge_break) + ring.meshes
    meshes += sb.meshes if sb else []
    meshes += mesh.terrain_meshes(rb, 150.0, flat, FRAME, extra=roundabouts.footprint(sb, ring, cut))
    checks = roundabouts.checks(rings, c, sec, FRAME)
    checks += [(s["junction"], validate.stub_check(s, c["s"], c["xy"], c["heading"], sec["half_left"],
                                                   sec["half_right"], FRAME)) for s in plan]
    return found, c, sec, rings, plan, ring, meshes, checks


# -- what the route stage records --------------------------------------------------------------------------------

def test_the_ring_is_recorded_in_the_order_it_s_driven_with_where_the_route_joins_and_leaves_it():
    g = ring_network()
    found = junctions.find(g, route_xy(g))
    (r,) = found["roundabouts"]
    assert r["oneway"] and r["clockwise"] and r["closed"]
    loop = np.asarray(r["ring"], float)
    a = np.unwrap(np.arctan2(loop[:, 1], loop[:, 0] - 480.0))
    assert np.all(np.diff(a) < 0)  # clockwise all the way round, as the ways are drawn
    entry, leave = r["route_ring_index"]
    assert loop[entry] == pytest.approx([450.0, 0.0], abs=0.01) and loop[leave] == pytest.approx([510.0, 0.0], abs=0.01)
    assert len(r["segment_way"]) == len(loop) - 1 and r["ways"][0]["tags"]["junction"] == "roundabout"
    # North Road leaves where the route is on the ring: a side road of the route's. South Road is the ring's exit.
    assert [(j["name"], j["side"]) for j in found["junctions"]] == [("North Road", "left")]
    assert [(e["name"], e["on_route"]) for e in r["exits"]] == [("North Road", True), ("South Road", False)]


def test_a_ring_drawn_against_its_ways_is_turned_round_and_a_two_way_ring_is_not_one_way():
    g = ring_network()
    found = junctions.find(g, route_xy(g))
    assert found["roundabouts"][0]["ring"][1][1] > 0  # the node after the west one is north of it: clockwise
    g2 = ring_network(oneway=True)
    g2.seg_fwd[g2.seg_way == 1], g2.seg_rev[g2.seg_way == 1] = g2.seg_rev[g2.seg_way == 1], g2.seg_fwd[g2.seg_way == 1]
    two_way = ring_network()
    ring_way = [k for k, w in enumerate(two_way.ways) if w["tags"].get("junction")][0]
    two_way.seg_rev[two_way.seg_way == ring_way] = True
    assert not junctions._driving_order(junctions._Network(two_way), [100, 101, 102, 100], True)[1]


def test_a_side_road_back_onto_the_ring_is_not_a_junction():
    g = ring_network(back_to_ring=True)
    found = junctions.find(g, route_xy(g))
    assert "Back Lane" not in [j["name"] for j in found["junctions"]]
    assert [s["reason"] for s in found["skipped"] if s["name"] == "Back Lane"] == ["roundabout"]


def test_a_side_road_stops_at_a_ring_the_route_doesn_t_drive():
    g = ring_network(ring_off_route=True)
    found = junctions.find(g, route_xy(g))
    (ring_street,) = [j for j in found["junctions"] if j["name"] == "Ring Street"]
    assert ring_street["ends"] == "roundabout" and ring_street["length_m"] == pytest.approx(60.0, abs=0.1)
    assert len(found["roundabouts"]) == 1  # the far ring isn't the route's


# -- the plan --------------------------------------------------------------------------------------------------------

def test_the_rest_of_the_ring_is_planned_with_its_ends_island_and_exit():
    found, c, sec, p = planned()
    assert p["skipped"] == []
    (r,) = p["roundabouts"]
    assert r["island_side"] == "right" and r["clockwise"]
    leaving, joining = r["ends"]
    assert leaving["end"] == "leaving" and joining["end"] == "joining"
    # The joining end's mouth comes first along the road, the leaving end's last; the ring takes the road's right side
    # from the first to the last.
    assert joining["mouth"]["rows"][1] < leaving["mouth"]["rows"][0]
    assert r["mouth"]["rows"] == [joining["mouth"]["rows"][0], leaving["mouth"]["rows"][1]]
    for end in r["ends"]:
        flares = end["flares"]
        assert sorted(f["island"] for f in flares.values()) == [False, True]
        assert all(f["radius_m"] >= stubs.FLARE_MIN_RADIUS_M - 1e-6 for f in flares.values())
    island = shapely.Polygon(r["island"]["outline"])
    assert island.is_valid and island.contains(shapely.Point(480.0, 0.0))
    assert r["island"]["inner_radius_m"] == pytest.approx(30.0 - 3.4, abs=1.0)  # a secondary ring: 6.8 m
    rows = np.asarray(r["rows"]["xy"], float)
    assert np.hypot(rows[:, 0] - 480.0, rows[:, 1]).mean() == pytest.approx(30.0, abs=0.5)
    assert (rows[:, 1] < 0).mean() > 0.6  # the rest of the ring: its southern side
    assert [(x["name"], x["closure"], x["parent"]) for x in r["exits"]] == [("South Road", "minor", "ring:0")]
    assert r["exits"][0]["junction"] == roundabouts.EXIT_ID_BASE + 1


def test_a_ring_only_touched_or_not_one_way_is_left_out():
    g = ring_network()
    found = junctions.find(g, route_xy(g))
    touched = {**found["roundabouts"][0], "route_ring_index": [0, 0]}
    two_way = {**found["roundabouts"][0], "oneway": False}
    c, sec = arrays(route_xy(g))
    p = roundabouts.plan([touched, two_way], c, sec, flat)
    assert p["roundabouts"] == [] and [s["reason"] for s in p["skipped"]] == ["touches", "not_one_way"]


def test_a_small_ring_is_still_drawn_and_its_island_has_no_trees():
    found, c, sec, p = planned(radius=12.0)
    (r,) = p["roundabouts"]
    assert not r["island"]["trees"]
    zone = roundabouts.zone(p["roundabouts"], 4.0)
    assert zone.contains(shapely.Polygon(r["island"]["outline"]).buffer(-0.01))
    big = planned(radius=30.0)[3]["roundabouts"]
    assert big[0]["island"]["trees"]
    assert not roundabouts.zone(big, 4.0).contains(shapely.Point(480.0, 0.0))  # a big island's middle may have trees


def left_turn(radius, ring_lanes=None):
    """`ring_network` with a route that takes the ring's first exit, a left turn: from the west, off at the north."""
    g = ring_network(radius)
    xy = graph.route(g, np.array([[10.0, 0.0], [450.0 + radius, radius + 175.0]])).xy
    found = junctions.find(g, xy)
    if ring_lanes is not None:
        for w in found["roundabouts"][0]["ways"]:
            w["tags"]["lanes"] = str(ring_lanes)
    c, sec = arrays(xy)
    return found, c, sec, roundabouts.plan(found["roundabouts"], c, sec, flat)


@pytest.mark.parametrize("radius", [8.0, 9.0, 12.0])
def test_a_town_s_small_ring_is_drawn_with_every_exit(radius):
    """Most town rings are 5 to 11 m in radius (27 Dec 2026): with a big ring's flares they had no room for their exits,
    or weren't drawn at all."""
    (r,) = planned(radius)[3]["roundabouts"]
    assert [x["name"] for x in r["exits"]] == ["South Road"]
    assert shapely.Polygon(r["island"]["outline"]).area > 10.0


@pytest.mark.parametrize("radius", [8.0, 10.0, 15.0])
def test_a_ring_left_by_its_first_exit_is_drawn(radius):
    """The ring's line, smoothed, started a few centimetres outside the road's edge there, and the ring was left out."""
    found, c, sec, p = left_turn(radius)
    assert p["skipped"] == []
    (r,) = p["roundabouts"]
    assert len(r["exits"]) == 2  # east and south


@pytest.mark.parametrize("radius", [8.0, 9.0, 11.0])
def test_a_small_ring_is_built_joined_to_the_road_with_no_hole(radius):
    found, c, sec, rings, plan, ring, meshes, checks = built(radius)
    assert len(rings) == 1 and len(rings[0]["exits"]) == 1
    faults = validate.stub_failures(validate.mesh_nodes(meshes), checks)
    assert not {k: v for k, v in faults.items() if v}


def test_a_big_ring_keeps_its_flares():
    (r,) = planned(30.0)[3]["roundabouts"]
    assert r["ends"][0]["flares"]["upstream"]["radius_m"] > 3.0 and r["exits"][0]["flares"]["upstream"]["radius_m"] > 6.0


def test_the_centre_line_stops_round_a_one_lane_ring_and_not_round_a_two_lane_one():
    found, c, sec, p = left_turn(15.0)
    (r,) = p["roundabouts"]
    assert set(r["rows"]["style"]) == {"road_plain"}
    bare = roundabouts.unlined(p["roundabouts"], c["s"])
    at = c["s"][bare]
    assert at[0] == pytest.approx(r["mouth"]["from_m"], abs=1.0) and at[-1] == pytest.approx(r["mouth"]["to_m"], abs=1.0)
    found, c, sec, p = left_turn(15.0, ring_lanes=2)
    assert set(p["roundabouts"][0]["rows"]["style"]) == {"road"}
    assert not roundabouts.unlined(p["roundabouts"], c["s"]).any()


def test_a_power_pole_on_a_big_islands_edge_is_left_out_and_one_in_its_middle_stays():
    """Dec 2026, near Bungendore: a mapped pole 3 m in from an island's kerb failed the finished track's checks."""
    from mapcreator.core import power

    assert roundabouts.island_edges(planned(radius=12.0)[3]["roundabouts"], 4.0) is None  # `zone` has all of it
    big = planned(radius=30.0)[3]["roundabouts"]
    edges = roundabouts.island_edges(big, 4.0)
    west = shapely.Polygon(big[0]["island"]["outline"]).bounds[0]
    line = power.Line(xy=np.array([[west + 3.0, 0.0], [480.0, 0.0], [480.0, 200.0]]), kind=power.DISTRIBUTION)
    p = power.plan([line], np.array([[0.0, -900.0], [960.0, -900.0]]), 4.0, reach_m=2000.0, blocked=edges)
    assert p.in_junctions == 1
    assert sorted(s.xy[1] for s in p.supports) == [0.0, 200.0]


def test_a_trunk_further_in_on_a_big_island_stands_only_where_it_clears_the_island_s_edge():
    """Dec 2026, Coffs Harbour: a made-up gum 0.8 m in from the clear edge was kept by the height a dry forest's tree
    has, then drawn 62 m tall with a trunk 2.8 m through, and failed the finished track's checks."""
    from mapcreator.core import street_trees

    big = planned(radius=30.0)[3]["roundabouts"]
    edges = roundabouts.island_edges(big, 4.0)
    west = shapely.Polygon(big[0]["island"]["outline"]).bounds[0]
    xy = np.array([[west + 4.8, 0.0], [west + 4.8, 0.0], [west + 6.0, 0.0], [west + 3.0, 0.0]])
    height = np.array([62.0, 25.0, 62.0, 5.0])
    keep = roundabouts.off_the_edges(edges, xy, height)
    assert keep.tolist() == [False, True, True, False]
    trunks = shapely.buffer(shapely.points(xy[keep]), street_trees.TRUNK_PER_M * height[keep])
    assert not shapely.intersects(trunks, edges).any()
    assert roundabouts.off_the_edges(None, xy, height).all()


def test_an_island_s_trunks_are_looked_at_once_the_trees_have_their_own_heights():
    import inspect

    from mapcreator.pipeline import scenery_stage

    code = inspect.getsource(scenery_stage.run)
    assert code.rindex("with_heights(") < code.index("off_the_edges(") < code.index("_tree_fx(")


def test_side_roads_stubs_keep_off_the_ring():
    found, c, sec, p = planned()
    avoid = roundabouts.avoid(p["roundabouts"])
    plan = stubs.plan(found["junctions"], c, sec, flat, avoid=avoid)
    assert [s["name"] for s in plan["stubs"]] == ["North Road"]
    assert not shapely.Polygon(plan["stubs"][0]["outline"]).intersects(avoid)
    # A stub whose throat would reach the ring is left out.
    near = {**found["junctions"][0], "xy": [480.0, -30.0]}
    assert stubs.plan([near], c, sec, flat, avoid=avoid.buffer(40.0))["skipped"][0]["reason"] == "roundabout"


# -- the meshes and the checks --------------------------------------------------------------------------------------

def test_the_ring_island_and_exit_are_built_and_pass_the_stub_checks():
    found, c, sec, rings, plan, ring, meshes, checks = built()
    names = {m.name for m in meshes}
    assert {"1ROAD_RB0_000", "1ROAD_RB0_TN", "1ROAD_RB0_K", "1GRASS_RB0_I", "1GRASS_RB0_V000L", "1ROAD_JR0_000"} <= names
    assert not any(n.startswith("1GRASS_RB0_V") and n.endswith("R") for n in names)  # no verge on the island's side
    faults = validate.stub_failures(validate.mesh_nodes(meshes), checks)
    assert faults and all(v == [] for v in faults.values())
    kerb = next(m for m in meshes if m.name == "1ROAD_RB0_K")
    assert kerb.material == roundabouts.KERB_MATERIAL and "kerb" in textures.LIBRARY


def test_the_island_is_a_flush_apron_then_a_kerb_then_grass_and_nothing_else_covers_it():
    from mapcreator.core import stub_closures

    found, c, sec, rings, plan, ring, meshes, checks = built()
    r = rings[0]
    island = shapely.Polygon(r["island"]["outline"])
    inside = island.buffer(-0.5)
    for m in meshes:
        p = m.positions.astype(float)[m.triangles].mean(axis=1)
        e, n, h = FRAME.from_ac(p)
        hit = shapely.contains_xy(inside, e, n)
        if hit.any():
            assert m.name in ("1GRASS_RB0_I", "1ROAD_RB0_K"), m.name
    # Across the island's edge where it meets the road (the route's arc, where the line apexes): flush with the road's
    # edge and falling gently over the apron, so a wheel just past the edge never meets the kerb; then the kerb.
    top = stub_closures.TopSurface(meshes, FRAME, [tuple(island.buffer(5.0).bounds)])
    k = (r["island"]["mainline_rows"][0] + r["island"]["mainline_rows"][1]) // 2
    nrm = cl.normals(c["heading"][k:k + 1])[0]
    edge_pt = c["xy"][k] - nrm * sec["half_right"][k]  # the island is on the road's right
    edge_h = float(top(*(edge_pt + nrm * 0.02)))  # just inside the road
    apron, kerb_w, rise = roundabouts.ISLAND_APRON_M, roundabouts.ISLAND_KERB_W, roundabouts.ISLAND_KERB_H
    out = np.arange(0.05, apron - 0.05, 0.05)
    on_apron = top(*(edge_pt[:, None] - nrm[:, None] * out[None, :])) - edge_h
    assert on_apron.max() <= 0.005 and on_apron.min() >= -roundabouts.ISLAND_APRON_FALL * apron - 0.01
    beyond = float(top(*(edge_pt - nrm * (apron + kerb_w + 0.3)))) - edge_h
    assert beyond == pytest.approx(rise - roundabouts.ISLAND_APRON_FALL * apron, abs=0.03)
    concrete = next(m for m in meshes if m.name == "1ROAD_RB0_K")
    assert concrete.material == roundabouts.KERB_MATERIAL
    grass = next(m for m in meshes if m.name == "1GRASS_RB0_I")
    e, n, h = FRAME.from_ac(grass.positions.astype(float))
    on = shapely.contains_xy(island.buffer(-apron - kerb_w - 0.01), e, n)
    assert h[on].max() <= GROUND + rise + roundabouts.DOME_MAX_M + 0.03


def test_the_road_s_island_side_loses_its_verge_and_edge_line_between_the_ring_s_ends_only():
    found, c, sec, rings, plan, ring, meshes, checks = built()
    a, b = rings[0]["mouth"]["rows"]
    assert ring.cut["R"][a:b].all() and not ring.cut["R"][:a].any() and not ring.cut["R"][b:].any()
    assert ring.edge_break["R"][a + 1:b].all() and not ring.edge_break["L"].any()
    road = [m for m in meshes if m.name.startswith("1ROAD_RB0_0")]
    assert {m.material for m in road} == {"road_plain"}  # one lane round: no line down its middle
    inside = textures.edge_line_u("road_plain") + mesh.EDGE_BREAK_MARGIN_U
    u = np.concatenate([m.uvs[:, 0] for m in road])
    assert np.isclose(u, 1.0 - inside, atol=1e-6).any()  # the ring's island-side edge: no line
    assert np.isclose(u, 0.0, atol=1e-6).any()  # its outer edge keeps the painted line


def test_a_faulty_ring_is_left_out_whole_and_a_faulty_exit_alone():
    found, c, sec, p = planned()
    rings = p["roundabouts"]
    seen = []

    def build(state):
        seen.append((len(state[0]), len(state[1]), sum(len(r["exits"]) for r in state[1])))
        return state

    def check_exit(state, result):
        return {st["junction"]: ["seam"] for r in state[1] for st in r["exits"]}

    stubs_kept, rings_kept, _, dropped, dropped_rings = roundabouts.settle(([], rings), build, check_exit)
    assert len(rings_kept) == 1 and rings_kept[0]["exits"] == []
    assert [d["reason"] for d in dropped_rings] == ["build_check"] and "junction" in dropped_rings[0]

    def check_ring(state, result):
        return {("ring", r["id"], "joining"): ["seam"] for r in state[1]}

    _, rings_kept, _, _, dropped_rings = roundabouts.settle(([], rings), build, check_ring)
    assert rings_kept == [] and dropped_rings[0]["faults"] == ["joining: seam"]


def test_what_can_t_be_built_is_left_out_and_never_fails_the_build():
    _, _, _, p = divided()
    (r,) = p["roundabouts"]

    def build(state, bad=("joining",)):
        for ring in state[1]:
            for sp in ring["splitters"]:
                if sp["end"] in bad:
                    raise roundabouts.RingFault(ring["id"], f"its {sp['end']} splitter isn't simple", splitter=sp["end"])
        return state

    _, (kept,), result, _, dropped = roundabouts.settle(([], [r]), build, lambda *a: {})
    assert [sp["end"] for sp in kept["splitters"]] == ["leaving"] and result[1] == [kept]
    joining = next(sp for sp in r["splitters"] if sp["end"] == "joining")
    assert [(d["reason"], d["junction"]) for d in dropped] == [("build", joining["junction"])]

    def no_ring(state):
        if state[1]:
            raise roundabouts.RingFault(state[1][0]["id"], "no room for its island inside the kerb")
        return state

    _, kept, _, _, dropped = roundabouts.settle(([], [r]), no_ring, lambda *a: {})
    assert kept == [] and [d["faults"] for d in dropped] == [["no room for its island inside the kerb"]]


def test_masks_and_gate_intervals_cover_the_ring_s_stretch_of_the_road():
    found, c, sec, p = planned()
    r = p["roundabouts"][0]
    m = roundabouts.masks(p["roundabouts"], c["s"])
    lo, hi = r["mouth"]["from_m"], r["mouth"]["to_m"]
    assert m["R"][(c["s"] >= lo) & (c["s"] <= hi)].all() and not m["L"].any()
    total = float(c["s"][-1])
    (fwd,), (rev,) = roundabouts.layout_intervals(p["roundabouts"], c["s"], False), \
        roundabouts.layout_intervals(p["roundabouts"], c["s"], True)
    assert fwd[0] < lo < hi < fwd[1] and rev == pytest.approx((total - fwd[1], total - fwd[0]))


def test_the_ring_s_exit_closure_measures_its_clearance_from_the_ring():
    from mapcreator.core import stub_closures

    found, c, sec, rings, plan, ring, meshes, checks = built()
    every = plan + roundabouts.exit_stubs(rings)
    top = stub_closures.TopSurface(meshes, FRAME, stub_closures.areas(every))
    placed = stub_closures.place(every, found["junctions"] + roundabouts.exit_junctions(rings), c, sec, FRAME, top,
                                 parents=roundabouts.parents(rings), extra_road=roundabouts.paved(rings))
    south = next(r for r in placed.records if r["name"] == "South Road")
    assert south["elements"]["tape"]["d_m"] >= 4.0
    walls = [m for m in placed.meshes if m.name.startswith("1WALL_CLOSURE")]
    if walls:  # bales: solid, so 5 m clear of the ring's road as of the route's
        xz = np.vstack([m.positions[:, [0, 2]] for m in walls]).astype(float)
        e, n, _ = FRAME.from_ac(np.column_stack([xz[:, 0], np.zeros(len(xz)), xz[:, 1]]))
        assert shapely.distance(roundabouts.paved(rings), shapely.points(np.column_stack([e, n]))).min() >= 5.0


# -- the preview's warning ------------------------------------------------------------------------------------------

def test_fit_radius_finds_a_circle_from_an_arc():
    t = np.radians(np.linspace(10.0, 100.0, 7))
    assert roundabouts.fit_radius(np.column_stack([5 + 10.2 * np.cos(t), -3 + 10.2 * np.sin(t)])) == \
        pytest.approx(10.2, abs=1e-6)
    assert roundabouts.fit_radius(np.array([[0.0, 0.0], [1.0, 1.0]])) is None
    assert roundabouts.fit_radius(np.column_stack([np.arange(5.0), np.zeros(5)])) is None


@pytest.mark.parametrize("radius, warns", [(10.0, True), (10.3, True), (12.0, False), (25.0, False)])
def test_the_preview_warns_of_a_ring_of_10_3_m_or_less(radius, warns):
    g = ring_network(radius=30.0)
    xy = route_xy(g)
    notes = roundabouts.preview_notes(xy, [{"from_m": 450.0, "to_m": 500.0, "radius_m": radius}])
    assert bool(notes) == warns
    if warns:
        assert f"({radius:.0f} m radius)" in notes[0]["message"] and "generate it anyway" in notes[0]["message"]


def test_the_tightest_bend_near_a_ring_is_measured_as_validation_measures_the_road():
    # East along y = 0, round a 20 m half circle (tangent at both ends) and back west along y = 40.
    t = np.radians(np.arange(-90.0, 90.1, 5.0))
    xy = np.vstack([[[-200.0, 0.0], [-100.0, 0.0]], np.column_stack([20 * np.cos(t), 20 + 20 * np.sin(t)]),
                    [[-100.0, 40.0], [-200.0, 40.0]]])
    s = cl.cumulative(xy)
    r = roundabouts.tightest_near(xy, float(s[2]), float(s[-3]))
    # As validation's route check reads the profile's line: smoothed, its curvature smoothed over 2 m. The spline
    # overshoots a little where the straight meets the arc, so it's tighter than the drawn 20 m.
    from mapcreator.core import ai_line
    assert r == pytest.approx(float(ai_line.radius_of(cl.smooth(xy).curvature).min()), rel=1e-6)
    assert 14.0 < r < 20.0
    assert roundabouts.tightest_near(xy, 0.0, 10.0) > 100.0  # the straight, far from the bend


def test_the_preview_warns_where_the_route_looks_tighter_than_5_m_whatever_the_ring(monkeypatch):
    g = ring_network(radius=30.0)
    xy = route_xy(g)
    monkeypatch.setattr(roundabouts, "tightest_near", lambda xy, a, b, smooth=None: 3.7)
    (note,) = roundabouts.preview_notes(xy, [{"from_m": 450.0, "to_m": 500.0, "radius_m": None}])
    assert note["tightest_m"] == 3.7 and note["radius_m"] is None and "looks tighter" in note["message"]
    assert "about 3.7 m" in note["message"]


def test_graphhopper_previews_ask_for_the_roundabout_detail_and_warn_of_a_small_ring():
    seen = []
    t = np.radians(np.linspace(180.0, 0.0, 9))
    # Around Hobart, in degrees: a 10 m ring's half, 0.00012 degrees of latitude being about 13 m.
    lon = list(147.30 + np.linspace(-0.004, -0.00014, 6)) + list(147.30 + 0.000122 * np.cos(t)) + \
        list(147.30 + np.linspace(0.00014, 0.004, 6))
    lat = [-42.80] * 6 + list(-42.80 + 0.00009 * np.sin(t)) + [-42.80] * 6
    coords = [[a, b] for a, b in zip(lon, lat)]

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"paths": [{"distance": 700.0, "points": {"coordinates": coords},
                                                    "details": {"roundabout": [[0, 6, False], [6, 14, True],
                                                                               [14, 20, False]]}}]})

    router = GraphHopperRouter("http://router.example.org:8989", client=httpx.Client(transport=httpx.MockTransport(handler)))
    preview = router.preview([Waypoint(lon=147.296, lat=-42.80), Waypoint(lon=147.304, lat=-42.80)])
    assert seen[0]["details"] == ["roundabout", "street_name", "road_environment", "road_class", "road_access",
                                  "track_type", "surface"]
    (note,) = preview["roundabouts"]
    assert note["radius_m"] == pytest.approx(10.0, abs=0.5) and "small roundabout" in note["message"]


def _lacking(missing, message=None):
    """A GraphHopper whose graph has none of the details in `missing`, answering as GraphHopper 11 does."""
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body.get("details"))
        lacks = [d for d in body.get("details") or [] if d in missing]
        if lacks:
            return httpx.Response(400, json={"message": message or f"Cannot find the path details: [{', '.join(lacks)}]",
                                             "hints": [{"details": "java.lang.IllegalArgumentException"}]})
        return httpx.Response(200, json={"paths": [{"distance": 100.0, "points": {"coordinates": [
            [147.301, -42.8], [147.302, -42.8]]}}]})

    return GraphHopperRouter("http://router.example.org:8989", client=httpx.Client(transport=httpx.MockTransport(handler))), seen


def test_a_graphhopper_without_a_detail_is_asked_again_without_that_one_and_not_again():
    pts = [Waypoint(lon=147.301, lat=-42.8), Waypoint(lon=147.302, lat=-42.8)]
    router, seen = _lacking({"road_environment"})
    router.preview(pts)
    router.preview(pts)
    asked = ["roundabout", "street_name", "road_environment", "road_class", "road_access", "track_type", "surface"]
    assert seen == [asked, ["roundabout", "street_name", "road_class", "road_access", "track_type", "surface"],
                    ["roundabout", "street_name", "road_class", "road_access", "track_type", "surface"]]
    router, seen = _lacking({"roundabout", "road_environment"})
    assert "roundabouts" not in router.preview(pts)
    assert seen == [asked, ["street_name", "road_class", "road_access", "track_type", "surface"]]


def test_a_graphhopper_that_won_t_say_which_detail_it_lacks_is_asked_without_any():
    pts = [Waypoint(lon=147.301, lat=-42.8), Waypoint(lon=147.302, lat=-42.8)]
    router, seen = _lacking({"roundabout"}, message="Cannot find the path details")
    router.preview(pts)
    router.preview(pts)
    assert seen == [["roundabout", "street_name", "road_environment", "road_class", "road_access", "track_type",
                     "surface"], None, None]


# -- kerbs round a town roundabout ----------------------------------------------------------------------------------

def town_kerbs(c, rings, margin=10.0, path_m=None):
    """The route's kerbs as the kerb plan leaves them round a ring (`kerbs.plan`): full height both sides, 1.5 m
    asphalt footpaths (their backs `path_m` from the kerb), none on the ring's arc and `margin` either side, tapering
    over KERB_TAPER_M."""
    from mapcreator.core import kerbs

    s = c["s"]
    n = len(s)
    a, b = rings[0]["mouth"]["rows"]
    arc = (s >= s[a] + 8.0) & (s <= s[b] - 8.0)  # the route's arc: inside the mouth, the flares outside it
    free = ~kerbs._dilate(arc, s, margin)
    k = kerbs.ramp_in(free, s, kerbs.KERB_TAPER_M)
    full = np.full(n, kerbs.PATH_DEFAULT_M)
    back = full if path_m is None else np.full(n, path_m)
    return kerbs.Kerbs({"L": k, "R": k.copy()}, {"L": back, "R": back.copy()}, {"L": full, "R": full.copy()},
                       {"L": np.zeros(n, bool), "R": np.zeros(n, bool)})


def built_town(radius=30.0, path_m=None):
    """`built`, with the route kerbed up to the ring (`kerbs`, `roundabouts.kerb_fill`): its kerb pieces, the stubs'
    and the ring's, and the terrain."""
    from mapcreator.core import kerbs, pram_ramps

    found, c, sec, p = planned(radius)
    rings = p["roundabouts"]
    planned_k = town_kerbs(c, rings, path_m=path_m)
    filled = roundabouts.kerb_fill(rings, planned_k, c["s"])
    plan = stubs.plan(found["junctions"], c, sec, flat, avoid=roundabouts.avoid(rings))["stubs"]
    kb = pram_ramps.built_kerbs(filled, c["s"], [], rings)
    for st in plan:
        a, b = st["mouth"]["rows"]
        side = "L" if st["side"] == "left" else "R"
        if min(kb.k[side][a], kb.k[side][b]) >= 0.99:
            st["kerb"] = True
    caps = stubs.mainline_caps(plan, c["xy"], c["heading"], extra=roundabouts.centres(rings))
    rb = mesh.build_ribbon(c["xy"], c["z"], c["heading"], c["curvature"], sec["half_left"], sec["half_right"],
                           sec["slope_left"], sec["slope_right"], flat, skirt_cap_l=caps[0], skirt_cap_r=caps[1],
                           **kb.ribbon())
    sb = stubs.build(plan, rb, c["s"], FRAME, flat, skirt=True, main_xy=np.vstack([c["xy"], roundabouts.centres(rings)]),
                     kerbs=kb) if plan else None
    ring = roundabouts.build(rings, rb, c["s"], FRAME, flat, skirt=True,
                             others=np.vstack([c["xy"]] + [stubs._centre(s) for s in plan]), kerbs=kb)
    cut = {k: ring.cut[k] | (sb.cut[k] if sb else False) for k in "LR"}
    edge_break = {k: ring.edge_break[k] | (sb.edge_break[k] if sb else False) for k in "LR"}
    pieces = kerbs.Pieces.empty()
    s = c["s"]
    for side in "LR":
        q = kb.quads(side) & ~cut[side]
        cols = kerbs.ribbon_columns(rb, side, kb.k[side], np.zeros(len(s)), kb.paved[side])
        kerbs.add_strip(pieces, cols, q, s, kerbs.windows(s), np.zeros(len(s) - 1, bool))
    meshes = mesh.ribbon_meshes(rb, s, FRAME, cut=cut, edge_break=edge_break, kerb={k: kb.quads(k) for k in "LR"})
    meshes += kerbs.meshes(pieces, FRAME) + ring.meshes + (sb.meshes if sb else [])
    meshes += mesh.terrain_meshes(rb, 300.0, flat, FRAME, extra=roundabouts.footprint(sb, ring, cut))
    checks = roundabouts.checks(rings, c, sec, FRAME)
    checks += [(st["junction"], validate.stub_check(st, c["s"], c["xy"], c["heading"], sec["half_left"],
                                                    sec["half_right"], FRAME)) for st in plan]
    return found, c, sec, rings, plan, planned_k, filled, kb, ring, meshes, checks


def test_a_town_ring_is_kerbed_and_the_route_s_kerb_carried_to_its_mouths_and_along_its_arc():
    from mapcreator.core import kerbs

    found, c, sec, rings, plan, before, filled, kb, ring, meshes, checks = built_town()
    (r,) = rings
    assert r["kerb"] == {"path_m": kerbs.PATH_DEFAULT_M, "paved_m": kerbs.PATH_DEFAULT_M, "concrete": False}
    assert all(st["kerb"] for st in r["exits"])
    a, b = r["mouth"]["rows"]
    # The outer side (left: the island is on the right) is kerbed right along the arc; the island side up to the
    # mouth's first and last rows, and none inside it as built.
    assert (filled.k["L"][a - 20:b + 21] == 1.0).all() and (before.k["L"][a:b] == 0).any()
    assert filled.k["R"][a] == 1.0 and filled.k["R"][b] == 1.0
    assert (kb.k["R"][a + 1:b] == 0).all() and kb.k["R"][a] == 1.0 and kb.k["R"][b] == 1.0
    # The road's widths are the plan's: nothing here moves its edge.
    assert ring.stats["kerbed"] == 1 and ring.stats["kerb_returns"] == 2


def test_the_route_s_kerbs_run_on_past_a_ring_that_isn_t_drawn():
    from mapcreator.core import kerbs

    s = np.arange(200.0)
    full = np.ones(200)
    full[90:120] = 0.0
    right = full.copy()
    right[120:] = 0.0  # no kerb on the right past the ring: nothing to carry it on to
    path = np.where(s < 100, 2.0, 3.0)
    on = {"L": full, "R": right}
    k = kerbs.Kerbs(on, {"L": path, "R": path}, {"L": path, "R": path},
                    {"L": np.zeros(200, bool), "R": np.zeros(200, bool)})
    out = roundabouts.kerb_through([(100, 110)], k, s)
    assert out.k["L"].min() == 1.0 and out.path["L"][95] == 2.0 and out.path["L"][115] == 3.0
    np.testing.assert_array_equal(out.k["R"], right)
    assert roundabouts.kerb_through([(30, 40)], k, s) is k and roundabouts.kerb_through([], k, s) is k
    assert roundabouts.kerb_through([(100, 110)], None, s) is None


def test_an_untown_ring_is_left_as_it_was():
    from mapcreator.core import kerbs

    found, c, sec, p = planned()
    rings = p["roundabouts"]
    n = len(c["s"])
    bare = kerbs.Kerbs({"L": np.zeros(n), "R": np.zeros(n)}, {"L": np.zeros(n), "R": np.zeros(n)},
                       {"L": np.zeros(n), "R": np.zeros(n)}, {"L": np.zeros(n, bool), "R": np.zeros(n, bool)})
    assert roundabouts.kerb_fill(rings, bare, c["s"]) is bare and "kerb" not in rings[0]
    assert roundabouts.kerb_fill(rings, None, c["s"]) is None


def test_a_town_ring_s_kerb_footpath_returns_and_exit_are_drawn_joined_with_no_hole():
    from scipy.spatial import cKDTree

    from mapcreator.core import kerbs

    found, c, sec, rings, plan, before, filled, kb, ring, meshes, checks = built_town()
    names = {m.name for m in meshes}
    assert {"KERB_RB0_000", "1ROAD_RB0_KB000", "1FOOTWAY_RB0_000A", "1ROAD_RB0_KP000", "TGSI_RB0_000",
            "1ROAD_JR0_KB000"} <= names
    # Every hidden ramp's vertex is another ground mesh's: the ring's kerb meets its road, its footpath and the returns,
    # and the returns meet the route's kerb.
    ramps = [m for m in meshes if kerbs.is_ramp(m.name)]
    others = np.vstack([m.positions for m in meshes if validate.is_ground_mesh(m.name) and not kerbs.is_ramp(m.name)])
    gap = cKDTree(others).query(np.vstack([m.positions for m in ramps]))[0]
    assert gap.max() < 1e-3
    faults = validate.stub_failures(validate.mesh_nodes(meshes), checks)
    assert faults and all(v == [] for v in faults.values()), faults
    holes = validate.ground_holes(validate.mesh_nodes(meshes), near_m=40.0)[0]
    assert not holes.size, holes[:5]
    # No painted edge line along the ring's kerbed outer edge.
    road = [m for m in meshes if m.name.startswith("1ROAD_RB0_0")]
    u = np.concatenate([m.uvs[:, 0] for m in road])
    assert not np.isclose(u, 0.0, atol=1e-6).any()


@pytest.mark.parametrize("radius,path_m", [(7.0, 8.0), (10.0, 5.0)])
def test_no_ground_stands_over_a_kerb_round_a_corner_tighter_than_its_footpath_is_wide(radius, path_m):
    """In game (West Hobart, Dec 2026) grass covered the gutter where the route's kerb turns into a small ring's."""
    meshes = built_town(radius, path_m)[-2]
    ground = np.vstack([m.positions[m.triangles] for m in meshes if m.name.startswith("1GRASS_T")]).astype(float)
    kerb = np.vstack([m.positions[m.triangles] for m in meshes if m.name.startswith("KERB_")]).astype(float)
    area = shapely.area(shapely.polygons(kerb[:, :, [0, 2]]))
    kerb = kerb[area > 1e-3]  # not its face
    at, over = shapely.STRtree(shapely.polygons(ground[:, :, [0, 2]])).query(
        shapely.points(kerb.mean(axis=1)[:, [0, 2]]), predicate="within")
    assert len(kerb) > 100 and not len(at), np.unique(kerb[at].mean(axis=1).round(1), axis=0)


def test_a_town_ring_s_crossings_get_a_ramp_on_the_route_s_kerb_opposite_each_return():
    from mapcreator.core import pram_ramps

    found, c, sec, rings, plan, before, filled, kb, ring, meshes, checks = built_town()
    s = c["s"]
    st = roundabouts.crossing_stations(rings, s, c["xy"])
    assert len(st) == 2 and all(side == "L" for side, _ in st)
    a, b = rings[0]["mouth"]["rows"]
    assert s[a] - 1.0 <= st[0][1] <= s[a] + 10.0 and s[b] - 10.0 <= st[1][1] <= s[b] + 1.0
    x = {k: np.zeros(len(s)) for k in "LR"}
    doc = pram_ramps.plan(s, c["xy"], c["heading"], sec["half_left"], sec["half_right"], kb, x, found=found["junctions"],
                          stub_plan=plan, rings=rings)
    got = [r for r in doc["route"] if r["source"] == "roundabout"]
    assert len(got) == 2 and all(r["side"] == "L" for r in got)


def test_trees_keep_off_a_town_ring_s_footpath():
    found, c, sec, rings, *_ = built_town()
    r = rings[0]
    from mapcreator.core import kerbs

    plain = shapely.Polygon(r["outline"]).buffer(1.0)
    zone = roundabouts.zone(rings, 1.0)
    assert zone.contains(plain.buffer(kerbs.CHANNEL_M + r["kerb"]["path_m"] - 0.05))


def test_trees_keep_off_an_exit_s_road_past_a_stub_cut_short():
    # In Caroline Springs, Vic (Dec 2026), an exit's stub was cut to 14 m and trees stood on its road 54 m out: the
    # checks look at the road's first 100 m, so the build failed.
    p = planned()[3]
    r = p["roundabouts"][0]
    st = r["exits"][0]
    line = shapely.LineString(next(j["line"] for j in r["exit_junctions"] if j["id"] == st["junction"]))
    st["outline"] = line.interpolate(5.0).buffer(3.0).exterior.coords[:]
    st["rows"] = {**st["rows"], "xy": st["rows"]["xy"][:10]}
    zone = roundabouts.zone([r], 4.0)
    ((_, road), *_) = roundabouts.exit_roads(r)
    assert line.length > 60.0 and road.area == pytest.approx(line.length * st["width_m"], rel=0.02)
    assert zone.contains(road) and zone.contains(line.interpolate(line.length - 6.0).buffer(st["width_m"] / 2 + 1.0))


# -- splitter islands: a divided approach's other carriageway ---------------------------------------------------------

def divided_network(radius=30.0, step_deg=15.0, gap=12.0, merge=60.0, into_deg=-30.0, glancing=False):
    """A secondary road from the west into a ring of `radius` round (450 + radius, 0), driven clockwise, and on east
    from its eastern node, as `ring_network`, with both of its approaches divided over their last `merge` metres: the
    route's carriageway straight on along y = 0, the other one-way, swinging out to `gap` metres south of it and into
    the ring 30 degrees round from the route's node (the side the island is on; the leaving end's `into_deg`); a
    tertiary road north from the ring's top node. `glancing`: the leaving end's other carriageway runs its last 12 m
    into the ring nearly along it."""
    cx = 450.0 + radius
    wx, ex = cx - radius, cx + radius
    nodes, ways = {}, []
    angles = np.radians(np.arange(180.0, -180.0, -step_deg))  # clockwise, from the west node
    ring_ids = [100 + k for k in range(len(angles))]
    nodes |= {i: (cx + radius * np.cos(t), radius * np.sin(t)) for i, t in zip(ring_ids, angles)}
    at = {deg: ring_ids[int(round((180.0 - deg) / step_deg)) % len(ring_ids)] for deg in (0, 90, 180, into_deg, 210)}
    west = [(x, 0.0) for x in np.arange(0.0, wx - merge - 1e-6, 50.0)]
    nodes |= {k: p for k, p in enumerate(west)}
    east = [(ex + merge + d, 0.0) for d in np.arange(50.0, 1000.0 - ex - merge + 1e-6, 50.0)]
    nodes |= {300 + k: p for k, p in enumerate(east)}
    nodes[400], nodes[401] = (ex + merge, 0.0), (wx - merge, 0.0)
    u = np.linspace(0.0, 1.0, 7)[1:-1]
    swing = -gap * np.sin(np.pi / 2 * u)
    nodes |= {450 + k: (ex + merge * (1 - v), y) for k, (v, y) in enumerate(zip(u, swing))}
    nodes |= {470 + k: (wx - merge * (1 - v), y) for k, (v, y) in enumerate(zip(u, swing))}
    one_way = {"highway": "secondary", "oneway": "yes"}
    ways.append((1, list(range(len(west))) + [401], {"highway": "secondary"}))
    ways.append((11, [401, at[180]], one_way))
    ways.append((12, [at[210]] + [470 + k for k in range(len(u))][::-1] + [401], one_way))
    ways.append((2, ring_ids + [ring_ids[0]], {"highway": "secondary", "junction": "roundabout", "oneway": "yes"}))
    ways.append((3, [at[0], 400], one_way))
    ways.append((31, [400] + [300 + k for k in range(len(east))], {"highway": "secondary"}))
    last = []
    if glancing:
        th = np.radians(into_deg)
        tangent = np.array([np.sin(th), -np.cos(th)])  # the way the ring's driven there (clockwise)
        out = np.array([np.cos(th), np.sin(th)])
        nodes[460] = tuple(np.array(nodes[at[into_deg]]) - 12.0 * tangent + 1.5 * out)
        last = [460]
    ways.append((32, [400] + [450 + k for k in range(len(u))] + last + [at[into_deg]], one_way))
    for k, y in enumerate((60.0, 120.0, 180.0)):
        nodes[500 + k] = (cx, radius + y)
    ways.append((4, [at[90], 500, 501, 502], {"highway": "tertiary", "name": "North Road"}))
    els = [{"type": "node", "id": i, "lon": x, "lat": y} for i, (x, y) in nodes.items()]
    els += [{"type": "way", "id": w, "nodes": refs, "tags": tags} for w, refs, tags in ways]
    return graph.build({"elements": els}, IDENT)


def divided(short_of=None, **kw):
    """`planned` on `divided_network`. `short_of`: the leaving end's other carriageway mapped as ending that far from
    the route's centreline, short of it."""
    g = divided_network(**kw)
    xy = route_xy(g)
    found = junctions.find(g, xy)
    if short_of is not None:
        e = next(e for e in found["roundabouts"][0]["exits"] if e["way_id"] == 32)
        line, _, _ = cl.resample(np.asarray(e["line"], float), 0.25)
        e["line"] = line[np.abs(line[:, 1]) >= short_of].tolist()
    c, sec = arrays(xy)
    return found, c, sec, roundabouts.plan(found["roundabouts"], c, sec, flat)


def test_a_divided_approach_s_other_carriageway_is_planned_with_a_splitter_island_at_each_end():
    found, c, sec, p = divided()
    (r,) = p["roundabouts"]
    assert [sk["reason"] for sk in r["exits_skipped"]] == ["splitter", "splitter"]
    sps = {sp["end"]: sp for sp in r["splitters"]}
    assert set(sps) == {"leaving", "joining"}
    a, b = r["mouth"]["rows"]
    n = len(r["rows"]["xy"])
    for which, sp in sps.items():
        rf, (rn, rm), (ji, jo) = sp["flare_row"], sp["road_rows"], sp["ring_rows"]
        assert sp["width_m"] == 4.0  # one-way and untagged: one lane, not a two-way road's two
        if which == "leaving":  # out along the road from the mouth: the flare, the nose, where it merges
            assert rf == b and rf < rn < rm and 0 < ji < jo < n
        else:
            assert rf == a and rf > rn > rm and n - 1 > ji > jo > 0
        island, paved = shapely.Polygon(sp["island"]), shapely.Polygon(sp["paved"])
        assert island.is_valid and paved.is_valid and island.area > 50.0 and paved.area > 100.0
        assert island.intersection(paved).area < 1e-6
        assert island.intersection(shapely.Polygon(r["outline"])).area < 1e-6
    assert roundabouts.island_rows(r) == (sps["joining"]["road_rows"][1], sps["leaving"]["road_rows"][1])
    # Side roads' stubs, trees and posts keep off them.
    assert roundabouts.avoid(p["roundabouts"]).contains(shapely.Polygon(sps["leaving"]["island"]).buffer(-0.01))
    m = roundabouts.masks(p["roundabouts"], c["s"])
    assert m["R"][sps["leaving"]["road_rows"][1]] and m["R"][sps["joining"]["road_rows"][1]]


def test_a_carriageway_s_outer_edge_keeps_off_the_ring_past_where_it_leaves(monkeypatch):
    """Margaret River's Boodjidup Road Rotary: the edge grazed the ring's next vertex, and once rounded to the mesh's
    vertices the two crossed, which failed the build."""
    def least():
        _, _, _, p = divided(radius=36.0, gap=9.0, into_deg=-15.0)
        out = []
        for sp in p["roundabouts"][0]["splitters"]:
            ji, jo = sp["ring_rows"]
            ring = np.asarray(sp["paved"], float)[-(len(sp["inner"]) - 2) - abs(jo - ji):-(len(sp["inner"]) - 2)]
            out.append(shapely.LineString(np.asarray(sp["outer"], float)[:, :2]).distance(shapely.LineString(ring)))
        return out

    near, = least()
    assert roundabouts.SPLIT_RING_CLEAR_M <= near < 0.05
    monkeypatch.setattr(roundabouts, "SPLIT_RING_CLEAR_M", near + 0.01)
    assert all(d > near + 0.005 for d in least())  # nearer than allowed: it leaves the ring elsewhere, or isn't drawn


def test_carriageways_too_close_for_an_island_are_left_as_before():
    found, c, sec, p = divided(gap=5.0)
    (r,) = p["roundabouts"]
    assert r["splitters"] == []
    assert {sk["reason"] for sk in r["exits_skipped"]} == {"route_carriageway"}
    assert all(sk["why"] in ("no_room", "ring_corner") for sk in r["exits_skipped"])


def divided_built(town=False):
    """`built` (or `built_town`) on the divided approaches."""
    import test_roundabouts as here

    real = here.planned
    here.planned = lambda radius=30.0, **kw: divided()
    try:
        return built_town() if town else built()
    finally:
        here.planned = real


def test_a_splitter_and_its_carriageway_are_built_joined_to_the_road_and_ring_with_no_hole():
    found, c, sec, rings, plan, ring, meshes, checks = divided_built()
    names = {m.name for m in meshes}
    assert {"1ROAD_RB0_SN", "1ROAD_RB0_SK", "1GRASS_RB0_I"} <= names
    faults = validate.stub_failures(validate.mesh_nodes(meshes), checks)
    assert ("ring", 0, "splitter_leaving_paved") in faults and all(v == [] for v in faults.values()), faults
    holes = validate.ground_holes(validate.mesh_nodes(meshes), near_m=40.0)[0]
    assert not holes.size, holes[:5]
    # The road's verge comes out on the island side out to where each carriageway merges, and no further.
    r = rings[0]
    lo, hi = roundabouts.island_rows(r)
    assert ring.cut["R"][lo:hi].all() and not ring.cut["R"][hi + 1:hi + 5].any() and not ring.cut["R"][lo - 5:lo - 1].any()
    # The island's kerb rises 150 mm from the road's edge beside it, with no apron.
    kerb = next(m for m in meshes if m.name == "1ROAD_RB0_SK")
    road_edge = GROUND - section.CROWN * HALF
    assert np.isclose(kerb.positions[:, 1].max() - road_edge, roundabouts.ISLAND_KERB_H, atol=0.02)


def test_a_town_ring_s_kerb_runs_on_round_its_splitters_carriageways_with_no_return_or_crossing_at_them():
    from scipy.spatial import cKDTree

    from mapcreator.core import kerbs

    found, c, sec, rings, plan, before, filled, kb, ring, meshes, checks = divided_built(town=True)
    r = rings[0]
    lo, hi = roundabouts.island_rows(r)
    assert kb.k["R"][lo] == 1.0 and kb.k["R"][hi] == 1.0 and (kb.k["R"][lo + 1:hi] == 0).all()
    assert ring.stats["kerb_returns"] == 0 and roundabouts.crossing_stations(rings, c["s"], c["xy"]) == []
    ramps = [m for m in meshes if kerbs.is_ramp(m.name)]
    others = np.vstack([m.positions for m in meshes if validate.is_ground_mesh(m.name) and not kerbs.is_ramp(m.name)])
    assert cKDTree(others).query(np.vstack([m.positions for m in ramps]))[0].max() < 1e-3
    assert not validate.ground_holes(validate.mesh_nodes(meshes), near_m=40.0)[0].size


@pytest.mark.parametrize("kw", [{"glancing": True, "into_deg": -60.0, "gap": 22.0},
                                {"glancing": True, "into_deg": -45.0, "gap": 16.0}, {"short_of": 2.0}])
def test_a_carriageway_glancing_into_the_ring_or_mapped_just_short_of_the_road_still_gets_its_splitter(kw):
    """A carriageway running into the ring nearly along it (Kingston's Algona Road) leaves it with a smaller corner, or
    none; one whose outer edge ends just short of the road's edge (its Channel Highway, 0.37 m) merges where it's
    nearest."""
    found, c, sec, p = divided(**kw)
    (r,) = p["roundabouts"]
    assert {sp["end"] for sp in r["splitters"]} == {"leaving", "joining"}, r["exits_skipped"]


def test_a_carriageway_ending_well_short_of_the_road_is_left_as_before():
    found, c, sec, p = divided(short_of=3.0)
    (r,) = p["roundabouts"]
    assert {sp["end"] for sp in r["splitters"]} == {"joining"}
    assert any(sk.get("why") == "no_merge" for sk in r["exits_skipped"])
