"""Pram ramps on kerbed town roads, phase 3a (`core.pram_ramps`, `core.kerbs`): TSD-R18's type A cut into the KC kerb,
its level foot drawn and physical, TGSIs across it, and where the ramps go: at mapped crossings, the signals'
crosswalks and every kerbed side road's returns, clear of mouths, crossings, other ramps and the signals' posts."""

import numpy as np
import pytest
import shapely
from scipy.spatial import cKDTree

from mapcreator.core import kerbs, mesh, pram_ramps, section, stubs, textures, validate
from mapcreator.core.scene import LocalFrame
from mapcreator.pipeline import track_stage

FRAME = LocalFrame(0.0, 0.0, 0.0)
GROUND = 10.0


def rows(p=1.0, out_m=3.0, n=3, paved=1.5):
    lip = np.column_stack([np.arange(n, dtype=float), np.full(n, 5.0), np.full(n, GROUND)])
    out = lip + [0.0, out_m, 0.0]
    out[:, 2] = GROUND + kerbs.RAMP_RISE_M + kerbs.PATH_FALL * (out_m - kerbs.KC_WIDTH_M)
    return kerbs.columns(lip, out, np.ones(n), np.zeros(n), np.full(n, paved), np.full(n, p))


# -- the ramp's shape ------------------------------------------------------------------------------------------------

def test_a_ramp_s_foot_is_flush_with_the_channel_and_rises_1_in_10_to_the_kerb_s_top():
    c = rows()
    assert c.toe[0, 2] == pytest.approx(GROUND) and c.top[0, 2] == pytest.approx(GROUND)  # no face
    assert c.top[0, 1] == pytest.approx(c.toe[0, 1])
    run = c.back[0, 1] - c.top[0, 1]
    assert run == pytest.approx(kerbs.PRAM_RAMP_M)
    assert (c.back[0, 2] - c.top[0, 2]) / run == pytest.approx(0.1)


def test_a_narrow_footpath_shortens_the_ramp_to_1_in_8_at_most():
    c = rows(out_m=kerbs.CHANNEL_M + 1.4)  # 1.4 m of footpath: no room for 1.5 m and a 0.5 m landing
    run = c.back[0, 1] - c.top[0, 1]
    assert run == pytest.approx(kerbs.PRAM_MIN_RAMP_M)
    assert (c.back[0, 2] - c.top[0, 2]) / run == pytest.approx(1 / 8)


def test_no_ramp_leaves_the_kerb_exactly_as_it_was():
    lip = np.column_stack([np.arange(3.0), np.full(3, 5.0), np.full(3, GROUND)])
    out = lip + [0.0, 3.0, 0.15]
    a = kerbs.columns(lip, out, np.ones(3), np.array([0.0, 0.4, 1.0]), np.full(3, 1.5))
    b = kerbs.columns(lip, out, np.ones(3), np.array([0.0, 0.4, 1.0]), np.full(3, 1.5), np.zeros(3))
    for name in ("lip", "toe", "top", "back", "paved", "out"):
        assert np.array_equal(getattr(a, name), getattr(b, name))


def test_the_weight_is_level_over_two_rows_either_side_and_falls_over_1_5_m_wings():
    s = np.arange(40.0)
    p = kerbs.pram_weights(s, [20])
    assert p[19:22].min() == 1.0
    assert p[18] == pytest.approx(1 / 3) and p[22] == pytest.approx(1 / 3)
    assert p[17] == 0.0 and p[23] == 0.0
    assert kerbs.pram_span(s, 20) == (17.0, 23.0)
    assert list(np.flatnonzero(kerbs.full_quads(p))) == [19, 20]


def kerbed_road(n=401, half=3.0, ramps=(200,)):
    s = np.arange(n, dtype=float)
    xy = np.column_stack([s, np.zeros(n)])
    k = kerbs.ramp_in((s >= 100) & (s <= 300), s, kerbs.KERB_TAPER_M)
    kb = kerbs.Kerbs({"L": k, "R": k}, {"L": np.full(n, 2.5), "R": np.full(n, 2.5)},
                     {"L": np.full(n, 2.5), "R": np.full(n, 2.5)}, {"L": np.zeros(n, bool), "R": np.zeros(n, bool)})
    rb = mesh.build_ribbon(xy, np.full(n, GROUND), np.zeros(n), np.zeros(n), np.full(n, half), np.full(n, half),
                           np.full(n, section.CROWN), np.full(n, section.CROWN),
                           lambda x, y: np.full(np.shape(x), GROUND - 0.3), **kb.ribbon())
    p = kerbs.pram_weights(s, list(ramps))
    pieces = kerbs.Pieces.empty()
    for side in "LR":
        cols = kerbs.ribbon_columns(rb, side, kb.k[side], np.zeros(n), kb.paved[side], p)
        kerbs.add_strip(pieces, cols, kb.quads(side), s, kerbs.windows(s), np.zeros(n - 1, bool), p)
    return s, rb, kb, kerbs.meshes(pieces, FRAME)


def test_the_foot_is_drawn_physical_road_with_tgsis_and_no_hidden_ramp_under_it():
    s, rb, kb, out = kerbed_road()
    names = {m.name: m for m in out}
    foot = names["1ROAD_KP000"]
    assert foot.renderable and kerbs.is_pram(foot.name) and validate.is_road_mesh(foot.name)
    assert not kerbs.is_ramp(foot.name) and not kerbs.is_pram("1ROAD_KB000") and kerbs.is_pram("1ROAD_JKP001")
    tgsi = names["TGSI_000"]
    assert tgsi.material == kerbs.TGSI_MATERIAL and not validate.is_ground_mesh(tgsi.name)
    # The hidden ramp is gone under the two level quads each side: no ramp vertex inside the foot's span.
    hidden = names["1ROAD_KB000"]
    x = hidden.positions[:, 0]
    assert not ((x > 199.5) & (x < 200.5)).any()
    # The TGSIs: 0.3 m back from the face, 0.6 m deep, 8 mm over the ramp's surface.
    z = np.abs(tgsi.positions[:, 2])  # AC z is the region's -northing; the road runs along x
    assert z.min() == pytest.approx(3.0 + kerbs.CHANNEL_M + 0.3, abs=1e-3)
    assert z.max() == pytest.approx(3.0 + kerbs.CHANNEL_M + 0.9, abs=1e-3)


def test_every_hidden_ramp_vertex_is_shared_and_there_is_no_hole_round_a_ramp():
    s, rb, kb, out = kerbed_road(ramps=(150, 200, 250))
    road = mesh.ribbon_meshes(rb, s, FRAME, skirt=True, kerb={k: kb.quads(k) for k in "LR"})
    ramp = next(m for m in out if m.name == "1ROAD_KB000")
    others = np.vstack([m.positions for m in road + out
                        if not kerbs.is_ramp(m.name) and validate.is_ground_mesh(m.name)])
    gap, _ = cKDTree(others).query(ramp.positions)
    assert gap.max() < 1e-4
    terrain = mesh.terrain_meshes(rb, 60.0, lambda x, y: np.full(np.shape(x), GROUND - 0.3), FRAME)
    assert not validate.ground_holes(validate.mesh_nodes(road + out + terrain), near_m=20.0)[0].size


def test_the_tgsi_texture_and_material_are_our_own():
    assert "tgsi" in textures.LIBRARY and textures.tgsi().size == (256, 256)
    r, g, b = textures.mean_colour(textures.tgsi())
    assert r > b * 3 and g > b * 3  # yellow
    assert "tgsi" in track_stage.MATERIAL_PROPS


# -- where they go ---------------------------------------------------------------------------------------------------

def straight_plan(n=401, crossings=(), sites=(), x=None, found=(), stub_plan=(), kerbed=(100, 300)):
    s = np.arange(n, dtype=float)
    xy = np.column_stack([s, np.zeros(n)])
    k = kerbs.ramp_in((s >= kerbed[0]) & (s <= kerbed[1]), s, kerbs.KERB_TAPER_M)
    kb = kerbs.Kerbs({"L": k, "R": k}, {"L": np.full(n, 2.5), "R": np.full(n, 2.5)},
                     {"L": np.full(n, 2.5), "R": np.full(n, 2.5)}, {"L": np.zeros(n, bool), "R": np.zeros(n, bool)})
    x = x if x is not None else {"L": np.zeros(n), "R": np.zeros(n)}
    half = np.full(n, 4.0)
    return s, pram_ramps.plan(s, xy, np.zeros(n), half, half, kb, x, found=found, stub_plan=stub_plan, sites=sites,
                              crossings=[{"node": i, "xy": [a, 0.0], "at_m": a} for i, a in enumerate(crossings)])


def test_a_mapped_crossing_gets_a_ramp_each_side_and_one_off_the_kerb_gets_none():
    s, doc = straight_plan(crossings=(200.0, 50.0))
    assert [(r["side"], r["station_m"], r["source"]) for r in doc["route"]] == [("L", 200.0, "crossing"),
                                                                              ("R", 200.0, "crossing")]
    assert doc["route"][0]["from_m"] == 197.0 and doc["route"][0]["to_m"] == 203.0
    assert not doc["skipped"]  # 50 m isn't kerbed: nothing was wanted there


def test_a_ramp_moves_off_a_driveway_crossing_and_keeps_0_6_m_of_kerb_from_another():
    n = 401
    x = {"L": np.zeros(n), "R": np.zeros(n)}
    x["L"][203:206] = 1.0  # a driveway's crossing just past the node on the left
    s, doc = straight_plan(crossings=(200.0, 205.0), x=x)
    left = [r for r in doc["route"] if r["side"] == "L"]
    right = [r for r in doc["route"] if r["side"] == "R"]
    assert left[0]["to_m"] < 203.0 and left[0]["station_m"] < 200.0  # moved back off the crossing
    assert len(right) == 2 and right[1]["from_m"] - right[0]["to_m"] >= kerbs.PRAM_KERB_GAP_M
    s, doc = straight_plan(crossings=(200.0, 201.0))
    # A second node a metre on (a divided crossing's two halves): its ramps move along, at most 4 m, then give up.
    assert sum(r["side"] == "L" for r in doc["route"]) == 1
    assert {k["reason"] for k in doc["skipped"]} == {"no_clear_kerb"}


def test_a_mid_block_signal_crossing_gets_ramps_clear_of_its_posts():
    site = {"id": 0, "node": 9, "kind": "mid_block", "at_m": 220.0, "xy": [220.0, 0.0], "legs": []}
    s, doc = straight_plan(sites=[site])
    assert [(r["side"], r["station_m"]) for r in doc["route"]] == [("L", 220.0), ("R", 220.0)]
    for r in doc["route"]:  # the posts stand 3.5 m either side of the node (`signals.corner_stations`)
        assert r["from_m"] >= 216.5 + pram_ramps.POST_CLEAR_M and r["to_m"] <= 223.5 - pram_ramps.POST_CLEAR_M


def test_a_junction_s_crosswalks_across_the_route_sit_beside_its_corner_posts():
    from tests.test_stubs import junction

    j = junction(200.0, 90.0)
    legs = [{"route": "before", "side": None, "crossing": False}, {"route": "after", "side": None, "crossing": False},
            {"route": None, "side": "L", "crossing": False}]
    site = {"id": 0, "node": 0, "kind": "junction", "at_m": 200.0, "xy": [200.0, 0.0], "legs": legs}
    s, doc = straight_plan(sites=[site], found=[{**j, "node": 0}])
    assert len(doc["route"]) == 4 and {r["source"] for r in doc["route"]} == {"signals"}
    mouth_lo, mouth_hi = 200.0 - 2.9, 200.0 + 2.9  # the side road's carriageway, 5.8 m wide
    for r in doc["route"]:
        if r["side"] == "L":  # never into the side road's mouth
            assert r["to_m"] < mouth_lo or r["from_m"] > mouth_hi
    # With a crossing mapped on the leg before, that leg's ramps are the crossing's, not the corner's.
    legs[0]["crossing"] = True
    site["crossings_mapped"] = True
    s, doc = straight_plan(sites=[site], found=[{**j, "node": 0}], crossings=(185.0,))
    assert sorted((r["source"], r["station_m"]) for r in doc["route"]) == [("crossing", 185.0), ("crossing", 185.0)]


def test_a_return_s_ramp_leaves_0_3_m_of_kerb_and_a_short_return_gets_none():
    a = np.linspace(0, np.pi / 2, 9)
    arc = np.column_stack([5 * np.sin(a), 5 - 5 * np.cos(a)])  # a 5 m return, 7.9 m round
    d = pram_ramps.along(arc)
    c = pram_ramps.return_row(d)
    lo, hi = kerbs.pram_span(d, c)
    assert lo >= pram_ramps.RETURN_CLEAR_M and hi < d[-1]
    p = kerbs.pram_weights(d, [c])
    assert p[0] == 0 and p[-1] == 0 and kerbs.full_quads(p).any()
    assert pram_ramps.return_row(d[:5] * 0.8) is None
    paved = pram_ramps.return_paved(d, c, 2.0)
    assert paved[0] == 2.0 and paved[c] == 2.0 and paved[-1] == 0.0


def test_a_kerbed_side_road_gets_a_ramp_on_each_return_with_the_footpath_carried_round():
    from tests.test_stubs import FRAME as SFRAME, flat, junction, road

    c, sec = road()
    j = {**junction(300.0, 90.0), "flare_radius_m": kerbs.RETURN_M}
    st = stubs.plan([j], c, sec, flat())["stubs"][0]
    st["kerb"] = True
    n = len(c["s"])
    k = np.ones(n)
    kb = kerbs.Kerbs({"L": k, "R": k}, {"L": np.full(n, 2.5), "R": np.full(n, 2.5)},
                     {"L": np.full(n, 2.5), "R": np.full(n, 2.5)}, {"L": np.zeros(n, bool), "R": np.zeros(n, bool)})
    doc = pram_ramps.plan(c["s"], c["xy"], c["heading"], sec["half_left"], sec["half_right"], kb,
                          {"L": np.zeros(n), "R": np.zeros(n)}, found=[j], stub_plan=[st])
    assert {(r["junction"], r["flare"]) for r in doc["returns"]} == {(0, "upstream"), (0, "downstream")}
    rb = mesh.build_ribbon(c["xy"], c["z"], c["heading"], c["curvature"], sec["half_left"], sec["half_right"],
                           sec["slope_left"], sec["slope_right"], flat(), **kb.ribbon())
    pram = {(r["junction"], r["flare"]): r["centre_m"] for r in doc["returns"]}
    b = stubs.build([st], rb, c["s"], SFRAME, flat(), skirt=True, main_xy=c["xy"], kerbs=kb, pram=pram)
    assert b.stats["pram_ramps_on_returns"] == 2
    names = {m.name for m in b.meshes}
    assert {"1ROAD_JKP000", "TGSI_J000", "1FOOTWAY_J000A"} <= names
    plain = stubs.build([st], rb, c["s"], SFRAME, flat(), skirt=True, main_xy=c["xy"], kerbs=kb)
    assert "pram_ramps_on_returns" not in plain.stats and not any(kerbs.is_pram(m.name) for m in plain.meshes)
    # Nothing stands on them: the zone covers each ramp and its wings.
    z = pram_ramps.zone(doc, c["s"], c["xy"], c["heading"], sec["half_left"], sec["half_right"], [st])
    foot = next(m for m in b.meshes if m.name == "1ROAD_JKP000")
    pts = np.column_stack([foot.positions[:, 0], -foot.positions[:, 2]])
    assert shapely.contains_xy(z.buffer(1e-6), pts[:, 0], pts[:, 1]).all()


def test_crossing_nodes_on_the_route_are_found_and_others_left():
    route = np.array([[0.0, 0.0], [100.0, 0.0]])
    nodes = [{"id": 1, "xy": (40.0, 0.3), "tags": {"highway": "crossing", "crossing": "uncontrolled"}},
             {"id": 2, "xy": (60.0, 6.0), "tags": {"highway": "crossing"}},  # on a side road
             {"id": 3, "xy": (70.0, 0.0), "tags": {"highway": "traffic_signals"}},
             {"id": 4, "xy": (80.0, 0.0), "tags": {"crossing": "traffic_signals"}},
             {"id": 5, "xy": (90.0, 0.0), "tags": {"crossing": "no"}}]
    got = pram_ramps.find(route, nodes)["crossings"]
    assert [(c["node"], c["at_m"]) for c in got] == [(1, 40.0), (4, 80.0)]
    assert got[0]["crossing"] == "uncontrolled"


def test_station_masks_keep_posts_off_the_route_s_ramps():
    s, doc = straight_plan(crossings=(200.0,))
    m = pram_ramps.station_masks(doc, s)
    assert m["L"][197:204].all() and not m["L"][195] and not m["L"][205]
    assert pram_ramps.station_masks({"route": []}, s) is None
    assert pram_ramps.summary(doc)["by_source"] == {"crossing": 2}


def test_a_crossing_at_a_kerbed_side_road_s_corner_is_its_return_s_ramp():
    from tests.test_stubs import flat, junction, road

    c, sec = road()
    j = {**junction(300.0, 90.0), "flare_radius_m": kerbs.RETURN_M, "node": 0}
    st = stubs.plan([j], c, sec, flat())["stubs"][0]
    st["kerb"] = True
    n = len(c["s"])
    k = np.ones(n)
    kb = kerbs.Kerbs({"L": k, "R": k}, {"L": np.full(n, 2.5), "R": np.full(n, 2.5)},
                     {"L": np.full(n, 2.5), "R": np.full(n, 2.5)}, {"L": np.zeros(n, bool), "R": np.zeros(n, bool)})
    doc = pram_ramps.plan(c["s"], c["xy"], c["heading"], sec["half_left"], sec["half_right"], kb,
                          {"L": np.zeros(n), "R": np.zeros(n)}, found=[j], stub_plan=[st],
                          crossings=[{"node": 7, "xy": [297.0, 0.0], "at_m": 297.0}])
    assert [(r["side"], r["ref"]) for r in doc["served_by_returns"]] == [("L", 7)]
    assert [(r["side"], r["ref"]) for r in doc["route"]] == [("R", 7)]  # the far side has full kerb
    assert not doc["skipped"]


# -- timing gates ----------------------------------------------------------------------------------------------------

def test_a_timing_gate_moves_off_a_crossing_s_ramps_and_spans_the_road_clear_of_them():
    """A mapped crossing at the start gate's usual 50 m (Hobart's Davey Street, 8 Dec 2026): its ramps' feet are road
    out to 1.95 m from the lip, and a kerbed road's gate ends 0.95 m out, on them, so the validator failed it ("gate
    spans the road"). The gate moves clear of the ramps and their wings, both ends off the road."""
    from mapcreator.core.layout import (GATE_CLEAR_M, GATE_FROM_END_M, GATE_OUTSIDE_EDGE_M, RoadModel,
                                        gate_distances, logic_dummies)

    n, half = 401, 3.0
    s, doc = straight_plan(n, crossings=(GATE_FROM_END_M,), kerbed=(0, n - 1))
    assert sorted(r["side"] for r in doc["route"]) == ["L", "R"]
    xy = np.column_stack([s, np.zeros(n)])
    k = kerbs.ramp_in(np.ones(n, bool), s, kerbs.KERB_TAPER_M)
    kb = kerbs.Kerbs({"L": k, "R": k}, {"L": np.full(n, 2.5), "R": np.full(n, 2.5)},
                     {"L": np.full(n, 2.5), "R": np.full(n, 2.5)}, {"L": np.zeros(n, bool), "R": np.zeros(n, bool)})
    rb = mesh.build_ribbon(xy, np.full(n, GROUND), np.zeros(n), np.zeros(n), np.full(n, half), np.full(n, half),
                           np.full(n, section.CROWN), np.full(n, section.CROWN),
                           lambda x, y: np.full(np.shape(x), GROUND - 0.3), **kb.ribbon())
    pieces = kerbs.Pieces.empty()
    for side in "LR":
        p = kerbs.pram_weights(s, [r["row"] for r in doc["route"] if r["side"] == side])
        cols = kerbs.ribbon_columns(rb, side, kb.k[side], np.zeros(n), kb.paved[side], p)
        kerbs.add_strip(pieces, cols, kb.quads(side), s, kerbs.windows(s), np.zeros(n - 1, bool), p)
    meshes = (mesh.ribbon_meshes(rb, s, FRAME, skirt=True, kerb={k: kb.quads(k) for k in "LR"})
              + kerbs.meshes(pieces, FRAME))
    road = validate.RoadSurface(validate.mesh_nodes(meshes)["nodes"])
    model = RoadModel.from_arrays(s, xy, np.full(n, GROUND), np.zeros(n), np.zeros(n), np.zeros(n),
                                  np.full(n, half), np.full(n, half), np.full(n, section.CROWN),
                                  np.full(n, section.CROWN), False, kerb_l=k, kerb_r=k)
    # As the track stage places them on a kerbed stretch: GATE_BEHIND_M behind the kerb's face.
    wider = [(a, b, kerbs.CHANNEL_M + kerbs.GATE_BEHIND_M - GATE_OUTSIDE_EDGE_M) for a, b in kb.intervals(s, False)]

    def ends_on_road(avoid) -> list[bool]:
        gate = {d.name: np.asarray(d.position) for d in logic_dummies(model, FRAME, avoid, wider)}
        return [road.height(p[0], p[2], below=p[1] + 1.0, within=2.0) is not None
                for p in (gate["AC_AB_START_L"], gate["AC_AB_START_R"])]

    assert ends_on_road([]) == [True, True]  # where the regression put it
    avoid = pram_ramps.layout_intervals(doc["route"], s, False)
    start, _ = gate_distances(model, avoid)
    assert start != GATE_FROM_END_M and all(start <= a - GATE_CLEAR_M or start >= b + GATE_CLEAR_M for a, b in avoid)
    assert ends_on_road(avoid) == [False, False]
    # In reverse, the stretches are measured from the other end.
    back = pram_ramps.layout_intervals(doc["route"], s, True)
    assert back == sorted((s[-1] - b, s[-1] - a) for a, b in avoid)
