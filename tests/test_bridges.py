"""The route's own bridges (`core.bridges`): the plan (open spans, piers, parapets clear of mouths), the kerb strip in
the ribbon, the open deck with the terrain running on under it, the abutments' seams with the road and the ground, the
parapets' colliders flush with their faces, 1:2 batters on fills, the meshes' names and budget, and the checks."""

import math
from dataclasses import replace

import numpy as np
import pytest
import shapely

from mapcreator.core import bridges, mesh, section, validate
from mapcreator.core.scene import LocalFrame

FRAME = LocalFrame(0.0, 0.0, 0.0)
HALF = 3.2
CROWN = section.CROWN
DECK = 20.0
N = 401


def gully(depth=10.0, centre=200.0, width=80.0, angle=0.0):
    """A DEM: level at DECK, with a gully across the road `centre` metres along it, `width` across at the top, `depth`
    deep. The road heads `angle` radians north of east (`road`)."""
    def sample(x, y):
        along = np.asarray(x, float) * np.cos(angle) + np.asarray(y, float) * np.sin(angle)
        d = np.clip(1 - np.abs(along - centre) / (width / 2), 0, 1)
        return DECK - depth * np.sin(np.pi / 2 * d) ** 2
    return sample


def road(dem, rows=(165, 235), n=N, angle=0.0, radius=None, origin=(0.0, 0.0), grade=0.0):
    """A straight road from the origin at DECK, `angle` radians north of east (along y = 0 by default), a station
    every metre, 6.4 m wide, tagged a bridge on `rows`. `radius`: bending left on a curve this tight instead.
    `origin`: starting there instead (`dem` is then sampled from it, `far`). `grade`: rising this much a metre from
    DECK at the origin (the DEM as given: `graded` tilts it to match)."""
    s = np.arange(n, dtype=float)
    heading, curvature = np.full(n, angle), np.zeros(n)
    xy = np.column_stack([s * np.cos(angle), s * np.sin(angle)])
    if radius is not None:
        heading, curvature = angle + s / radius, np.full(n, 1.0 / radius)
        xy = radius * np.column_stack([np.sin(heading) - np.sin(angle), np.cos(angle) - np.cos(heading)])
    xy = xy + np.asarray(origin, float)
    bridge = np.zeros(n, bool)
    if rows is not None:
        bridge[rows[0]:rows[1] + 1] = True
    z_raw = dem(xy[:, 0], xy[:, 1])
    filled = bridge.copy()
    if rows is not None:
        filled[rows[0] - 3:rows[1] + 4] = True
    c = {"s": s, "xy": xy, "heading": heading, "curvature": curvature, "z": DECK + grade * s,
         "z_raw": z_raw, "bridge": bridge, "filled": filled, "tunnel": np.zeros(n, bool), "under": np.zeros(n, bool),
         "run": np.zeros(n, int), "grade": np.full(n, float(grade))}
    sec = {"half_left": np.full(n, HALF), "half_right": np.full(n, HALF), "slope_left": np.full(n, CROWN),
           "slope_right": np.full(n, CROWN), "style": np.zeros(n, np.int8)}
    return c, sec


def graded(dem, grade, angle=0.0):
    """`dem` rising `grade` a metre along a straight road heading `angle` (`road`), as the road does."""
    def sample(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        return dem(x, y) + grade * (x * np.cos(angle) + y * np.sin(angle))
    return sample


def far(dem, origin):
    """`dem` (a sampler about the origin) moved to `origin`."""
    return lambda x, y: dem(np.asarray(x, float) - origin[0], np.asarray(y, float) - origin[1])


def built(dem=None, rows=(165, 235), skirt=True, mouths=None, corridor=120.0, angle=0.0, fine=None, radius=None,
          origin=None, grade=0.0, masonry=None, timber=None):
    """Everything the mesh stage builds for the road and its bridge, in its order. `fine`: the centreline's `fine`
    (all of it, or a mask), or None for a profile without it. `radius`: the road on a curve (`road`). `origin`: the
    road and `dem` moved there (a projected CRS's coordinates, as a build has them), with the frame's origin there.
    `grade`: the road rising this much a metre (`road`); give a `dem` tilted to match (`graded`). `masonry`: as `plan`'s."""
    dem = dem or gully(angle=angle)
    frame = FRAME
    if origin is not None:
        dem, frame = far(dem, origin), LocalFrame(origin[0], origin[1], 0.0)
    c, sec = road(dem, rows, angle=angle, radius=radius, origin=origin or (0.0, 0.0), grade=grade)
    if fine is not None:
        c["fine"] = np.broadcast_to(np.asarray(fine, bool), (N,)).copy()
    plan = bridges.plan(c, mouths=mouths, names=["Test Road"], masonry=masonry, timber=timber)
    decks = bridges.Decks(plan, c, sec, mouths)
    return c, sec, plan, decks, *built_again(decks, dem, frame, corridor, skirt)


def built_again(decks, dem, frame=FRAME, corridor=120.0, skirt=True):
    """The road, the ground and `decks` as they now stand: the ribbon, its and the ground's meshes, and the decks'."""
    c, sec = decks.c, decks.sec
    rb = mesh.build_ribbon(c["xy"], c["z"], c["heading"], c["curvature"], sec["half_left"], sec["half_right"],
                           sec["slope_left"], sec["slope_right"], decks.embanked(dem), **decks.verges())
    extra = decks.footprint(rb, None)
    ground = decks.ground(dem)
    extra = decks.footprint_points(extra, ground)
    meshes = mesh.ribbon_meshes(rb, c["s"], frame, skirt=skirt, cut=decks.cut(None), kerb=decks.kerb())
    meshes += mesh.terrain_meshes(rb, corridor, ground, frame, fold_skirt=not skirt, extra=extra)
    deck_meshes, stats = decks.meshes(rb, frame, ground)
    return rb, meshes, deck_meshes, stats


def triangles(meshes, prefix=None):
    out = [m.positions.astype(float)[m.triangles] for m in meshes if prefix is None or m.name.startswith(prefix)]
    return np.concatenate(out) if out else np.zeros((0, 3, 3))


def ac(points, h=None):
    p = np.asarray(points, float).reshape(-1, 2)
    return FRAME.to_ac(p[:, 0], p[:, 1], np.zeros(len(p)) if h is None else h)


def verts(meshes, prefix=None):
    return {tuple(v) for v in triangles(meshes, prefix).reshape(-1, 3).astype(np.float32).tolist()}


# -- the plan ----------------------------------------------------------------------------------------------------------

def test_a_bridge_over_a_deep_gully_is_an_open_deck_with_piers_about_every_25_m():
    c, sec = road(gully())
    (b,) = bridges.plan(c, names=["Test Road"])
    assert b["rows"] == [165, 235] and b["name"] == "Test Road" and b["look"] == "open"
    a, bb = b["open_rows"]
    gap = c["z"] - c["z_raw"]
    # From the first station whose gap reaches 1.5 m to the last.
    assert gap[a] >= bridges.OPEN_GAP_M > gap[a - 1] and gap[bb] >= bridges.OPEN_GAP_M > gap[bb + 1]
    assert b["gap_max_m"] == pytest.approx(10.0, abs=0.01)
    piers = np.asarray(b["piers_m"])
    assert len(piers) == round((bb - a) / bridges.PIER_SPAN_M) - 1
    assert np.diff(np.concatenate([[a], piers, [bb]])) == pytest.approx((bb - a) / (len(piers) + 1), abs=1.0)


def test_a_shallow_bridge_keeps_the_road_on_the_ground_with_parapets_and_a_short_one_gets_no_piers():
    c, sec = road(gully(depth=1.2))
    (b,) = bridges.plan(c)
    assert b["look"] == "parapets" and b["open_rows"] is None and b["piers_m"] == []
    m = bridges.masks([b], N)
    assert m["L"][165:236].all() and m["R"][165:236].all() and m["L"].sum() == 71
    c, sec = road(gully(depth=4.0, width=24.0), rows=(185, 215))
    (b,) = bridges.plan(c)
    assert b["look"] == "open" and b["piers_m"] == []  # shorter than a span


def test_the_open_span_keeps_clear_of_side_roads_mouths_and_the_parapet_out_of_them():
    c, sec = road(gully())
    mouths = {"L": np.zeros(N, bool), "R": np.zeros(N, bool)}
    mouths["L"][160:172] = True  # a side road meeting the route at the bridge's west end
    (b,) = bridges.plan(c, mouths=mouths)
    a, bb = b["open_rows"]
    assert a >= 172 + bridges.MOUTH_CLEAR_M
    m = bridges.masks([b], N, mouths)
    assert not m["L"][160:172].any() and m["L"][172:236].all() and m["R"][165:236].all()


def test_untagged_bridges_and_tunnels_are_not_bridges():
    c, sec = road(gully(), rows=None)
    assert bridges.plan(c) == []


# -- on coarse ground --------------------------------------------------------------------------------------------------

def level(x, y):
    """A coarse DEM that can't see the gully under the bridge: level with the road."""
    return np.full(np.shape(x), DECK)


def test_the_assumed_gap_deepens_from_the_abutments_to_a_depth_set_by_the_bridge_s_length():
    assert bridges.coarse_depth(10.0) == pytest.approx(3.0)
    assert bridges.coarse_depth(40.0) == pytest.approx(4.5)
    assert bridges.coarse_depth(75.0) == pytest.approx(6.25)
    assert bridges.coarse_depth(500.0) == bridges.COARSE_DEPTH_M[2]
    s = np.arange(100.0)
    g = bridges.assumed_gap(s, 10, 80, 6.0)
    assert len(g) == 71 and g[0] == g[-1] == pytest.approx(bridges.ABUT_GAP_M)
    assert g[1] - g[0] == pytest.approx(bridges.COARSE_BANK) and g.max() == 6.0
    assert (g >= bridges.OPEN_GAP_M).all()


def test_a_bridge_on_coarse_ground_is_an_open_deck_with_piers_where_the_dem_sees_no_gap():
    c, sec = road(level)
    (fine,) = bridges.plan(c)  # no `fine` in the profile: as before
    c["fine"] = np.ones(N, bool)
    assert bridges.plan(c) == [fine]  # LiDAR: as before
    assert fine["look"] == "parapets" and fine["assumed_gap_m"] is None
    c["fine"] = np.zeros(N, bool)
    (b,) = bridges.plan(c)
    assert b["assumed_gap_m"] == pytest.approx(bridges.coarse_depth(70.0)) == 6.0
    assert b["look"] == "open" and b["open_rows"] == [165, 235] and b["gap_max_m"] == 0.0  # the DEM's own gap
    assert len(b["piers_m"]) == 2
    assert np.array_equal(c["z"], np.full(N, DECK))  # the profile is the profile's: no climb
    # Mostly LiDAR: as before.
    c["fine"][:] = True
    c["fine"][165:190] = False
    assert bridges.plan(c)[0]["assumed_gap_m"] is None


def test_a_road_railway_or_path_under_the_bridge_leaves_it_to_the_dem():
    c, sec = road(level)
    c["fine"] = np.zeros(N, bool)
    under = bridges.under_stations(c, [{"relation": "under", "xy": [200.0, 1.0]},
                                       {"relation": "over", "xy": [300.0, 0.0]}])
    assert np.flatnonzero(under).tolist() == [200]
    (b,) = bridges.plan(c, under=under)
    assert b["assumed_gap_m"] is None and b["look"] == "parapets"


def test_on_coarse_ground_the_ground_under_the_open_span_is_carved_and_rises_at_1_in_2_beside_it():
    c, sec, plan, decks, rb, meshes, deck_meshes, stats = built(dem=level, fine=False)
    (b,) = plan
    depth = b["assumed_gap_m"]
    terrain = validate._Cover(triangles(meshes, "1GRASS"))
    # Under the middle of the deck the ground is the assumed gap down.
    mid = ac([[200.0, 0.0], [200.0, 2.0], [200.0, -3.0]])[:, [0, 2]]
    assert terrain.top(mid) == pytest.approx(DECK - depth, abs=0.05)
    # Beside the deck it rises at 1:2 from GUARD_M past the fascia, to the DEM.
    edge = HALF + bridges.KERB_M + bridges.PARAPET_W + bridges.GUARD_M
    ground = decks.ground(level)
    for off in (4.0, 8.0):
        h = ground(np.array([200.0, 200.0]), np.array([edge + off, -edge - off]))
        assert h == pytest.approx(DECK - depth + bridges.BATTER * off)
    assert ground(np.array([200.0]), np.array([edge + 2 * depth + 1.0]))[0] == DECK
    # Past the abutments the ground is the DEM's.
    assert ground(np.array([160.0, 240.0]), np.array([8.0, -8.0])) == pytest.approx(DECK)
    # Piers stand on the carved ground, and the open deck passes its checks with no hole round it.
    assert stats["piers"] == 2
    concrete = triangles(deck_meshes, "BRIDGE_0").reshape(-1, 3)
    for at in b["piers_m"]:
        near = concrete[np.abs(concrete[:, 0] - at) < 1.2]
        assert near[:, 1].min() < DECK - depth - 0.3
    assert validate.bridge_failures(validate.mesh_nodes(meshes + deck_meshes),
                                    [(0, chk) for chk in bridges.checks(decks.records(rb), FRAME)]) == {0: []}
    holes, _ = validate.ground_holes(validate.mesh_nodes(meshes + deck_meshes))
    assert not len(holes), holes[:5]


def test_a_shoreline_s_points_keep_clear_of_an_open_deck():
    decks = built(dem=level, fine=False)[3]
    edge = HALF + bridges.KERB_M + bridges.PARAPET_W + bridges.GUARD_M
    under, beside, clear = [200.0, 0.0], [200.0, edge + 1.0], [200.0, edge + bridges.BANK_OFF_M + 1.0]
    assert decks.clear_of(np.array([under, beside, clear])).tolist() == [clear]
    assert decks.clear_of(np.empty((0, 2))).shape == (0, 2)
    c, sec = road(level)  # no open deck: every point stays
    assert len(bridges.Decks(bridges.plan(c), c, sec).clear_of(np.array([under, beside, clear]))) == 3


def test_carving_only_ever_lowers_the_ground_and_never_on_fine_ground():
    dem = gully()
    c, sec, plan, decks, rb, meshes, deck_meshes, stats = built(dem=dem, fine=False)
    (b,) = plan
    x, y = np.meshgrid(np.arange(150.0, 250.0, 1.0), np.arange(-30.0, 30.0, 1.0))
    carved = bridges.carved(dem, c, sec, plan)(x, y)
    assert (carved <= dem(x, y) + 1e-9).all()
    # Where the gully is deeper than the assumed gap the ground is the DEM's.
    assert carved[30, 50] == dem(np.array([200.0]), np.array([0.0]))[0]
    # On fine ground nothing is carved.
    c2, sec2, plan2, *_ = built(dem=dem, fine=True)
    assert bridges.carved(dem, c2, sec2, plan2) is dem


# -- the ribbon and the ground -----------------------------------------------------------------------------------------

def test_the_kerb_strip_replaces_the_verge_on_the_bridge_in_the_same_ribbon():
    c, sec, plan, decks, rb, meshes, deck_meshes, stats = built()
    k = rb.road_cols.start - 1
    edge_h = DECK - CROWN * HALF
    # On the bridge the verge column is the kerb: KERB_M out, KERB_RISE_M up; beside it the 2 m grass verge as before.
    assert rb.n[200, k] == pytest.approx(HALF + bridges.KERB_M) and rb.h[200, k] == pytest.approx(edge_h + 0.1)
    assert rb.n[100, k] == pytest.approx(HALF + mesh.VERGE_M)
    # The kerb mesh shares the road's edge vertices and the verge's last row exactly, so there's no crack.
    kerb = [m for m in deck_meshes if m.name.startswith("1ROAD_BK")]
    assert sorted(m.name for m in kerb) == ["1ROAD_BK0L", "1ROAD_BK0R"] and {m.material for m in kerb} == {"kerb"}
    kv = verts(kerb)
    road = verts(meshes, "1ROAD_")
    edge = ac(np.column_stack([rb.e[165:236, k + 1], rb.n[165:236, k + 1]]), rb.h[165:236, k + 1]).astype(np.float32)
    assert all(tuple(v) in kv for v in edge.tolist()) and all(tuple(v) in road for v in edge.tolist())
    grass = verts(meshes, "1GRASS_V")
    for row in (165, 235):
        p = ac([[rb.e[row, k], rb.n[row, k]]], [rb.h[row, k]]).astype(np.float32)
        assert tuple(p[0].tolist()) in kv and tuple(p[0].tolist()) in grass
    # No grass verge on the bridge.
    gx = triangles(meshes, "1GRASS_V").mean(axis=1)
    on_deck = (gx[:, 0] > 165.5) & (gx[:, 0] < 234.5) & (np.abs(gx[:, 2]) < HALF + bridges.KERB_M)
    assert not on_deck.any()


@pytest.mark.parametrize("skirt", [True, False])
def test_the_terrain_runs_on_under_the_open_deck_with_no_hole_and_nothing_over_it(skirt):
    c, sec, plan, decks, rb, meshes, deck_meshes, stats = built(skirt=skirt)
    (b,) = plan
    a, bb = b["open_rows"]
    terrain = validate._Cover(triangles(meshes, "1GRASS"))
    # Under the middle of the deck the ground is the gully's floor, not an embankment.
    mid = ac([[200.0, 0.0], [200.0, 2.0], [200.0, -3.0]])[:, [0, 2]]
    assert terrain.top(mid) == pytest.approx(DECK - 10.0, abs=0.3)
    # Over the whole open span, nothing within CLEAR_M of the underside, and no hole anywhere round the bridge.
    deck = shapely.box(a + 1.0, -HALF - 1.0, bb - 1.0, HALF + 1.0)
    pts = validate._grid_in(deck, 0.53)
    under = DECK - CROWN * HALF + bridges.KERB_RISE_M - bridges.DECK_DEPTH_M
    top = terrain.top(ac(pts)[:, [0, 2]])
    assert np.isfinite(top).all() and (top <= under - bridges.CLEAR_M + 1e-6).all()
    around = validate._grid_in(shapely.box(150.0, -30.0, 250.0, 30.0), 0.71)
    covers = validate._Cover(triangles(meshes + deck_meshes))
    assert np.isfinite(covers.top(ac(around)[:, [0, 2]])).all()
    assert validate.bridge_failures(validate.mesh_nodes(meshes + deck_meshes),
                                    [(0, chk) for chk in bridges.checks(decks.records(rb), FRAME)]) == {0: []}


# Lines across the terrain's lattice that left a hole beside an abutment while the terrain wasn't constrained to the
# footprint's outline (`mesh._constrain`).
@pytest.mark.parametrize("angle, shift", [(0.21, 1.3), (1.19, 0.0), (1.68, 0.0), (2.17, 1.3)])
@pytest.mark.parametrize("skirt", [True, False])
def test_no_hole_round_a_bridge_whatever_its_line_across_the_terrain_s_lattice(angle, shift, skirt):
    dem = gully(angle=angle, centre=200.0 + shift)
    c, sec, plan, decks, rb, meshes, deck_meshes, stats = built(dem=dem, angle=angle, skirt=skirt)
    along, across = np.meshgrid(np.arange(150.0, 250.0, 0.43), np.arange(-30.0, 30.0, 0.43))
    a, n = along.ravel(), across.ravel()
    pts = np.column_stack([a * np.cos(angle) - n * np.sin(angle), a * np.sin(angle) + n * np.cos(angle)])
    covers = validate._Cover(triangles(meshes + deck_meshes))
    assert np.isfinite(covers.top(ac(pts)[:, [0, 2]])).all()
    holes, _ = validate.ground_holes(validate.mesh_nodes(meshes + deck_meshes))  # the validator's own check
    assert not len(holes), holes[:5]


def test_each_abutment_s_face_shares_the_road_s_row_and_the_terrain_s_foot():
    c, sec, plan, decks, rb, meshes, deck_meshes, stats = built()
    (b,) = plan
    a, bb = b["open_rows"]
    face = verts(deck_meshes, "BRIDGE_0")
    road_and_kerb = verts(meshes, "1ROAD_") | verts(deck_meshes, "1ROAD_BK")
    terrain = verts(meshes, "1GRASS_T")
    c0, c1 = rb.road_cols.start, rb.road_cols.stop  # the road's columns; the kerb's outer edges either side
    for row in (a, bb):
        top = ac(np.column_stack([rb.e[row, c0:c1], rb.n[row, c0:c1]]), rb.h[row, c0:c1]).astype(np.float32)
        assert all(tuple(v) in face and tuple(v) in road_and_kerb for v in top.tolist())
        foot, h = decks.spans[0].feet[row]
        fv = ac(foot, h).astype(np.float32)
        assert all(tuple(v) in face and tuple(v) in terrain for v in fv.tolist())
        # The foot is under the deck, well below the road: the wall drops to the ground.
        assert (h <= DECK - CROWN * HALF - bridges.DECK_DEPTH_M - bridges.CLEAR_M + 0.1 + 1e-6).all()
        # Its outer corners are the kerb's outer edges, which the kerb and the ground beside the bridge share.
        for col in (c0 - 1, c1):
            p = ac([[rb.e[row, col], rb.n[row, col]]], [rb.h[row, col]]).astype(np.float32)
            assert tuple(p[0].tolist()) in face and tuple(p[0].tolist()) in road_and_kerb
            assert tuple(p[0].tolist()) in terrain | verts(meshes, "1GRASS_V")
    # No hole the validator can find round the bridge: the ground covers everything beyond each open edge.
    holes, _ = validate.ground_holes(validate.mesh_nodes(meshes + deck_meshes))
    assert not len(holes), holes[:5]


def test_the_ground_under_the_deck_starts_within_the_checks_first_metre_of_each_abutment():
    # An abutment's outer corners are at the deck's level; with the first points under the deck 2 m in, a terrain
    # triangle from a corner reached in past the checks' first metre within 0.45 m of the underside, and the deck was
    # built on the ground (Wanneroo Road over the Mitchell Freeway's ramps, 1 Dec 2026).
    c, sec, plan, decks, rb, meshes, deck_meshes, stats = built()
    (sp,) = decks.spans
    pts = decks._under(rb, sp)
    rows = decks._nearest_rows(sp, pts)
    s = c["s"]
    assert s[rows.min()] - s[sp.a] <= bridges.GROUND_END_M <= 1.0
    assert s[sp.b] - s[rows.max()] <= bridges.GROUND_END_M
    # Every edge row of the deck's check (the deck less its first and last metre) has ground points under it.
    assert {sp.a + 1, sp.b - 1} <= set(rows.tolist())


def cutting(depth, centre=200.0, width=40.0, angle=0.0, radius=None):
    """A DEM: level at DECK, with a flat-floored cutting `depth` deep across the road (`road`, the same `angle` or
    `radius`), `width` along it, its middle `centre` metres along the road."""
    def sample(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        if radius is None:
            along = x * np.cos(angle) + y * np.sin(angle)
        else:  # round the curve's centre, from the road's start
            cx, cy = -radius * np.sin(angle), radius * np.cos(angle)
            along = radius * np.mod(np.arctan2(y - cy, x - cx) - np.arctan2(-cy, -cx), 2 * np.pi)
        return np.where(np.abs(along - centre) < width / 2, DECK - depth, DECK)
    return sample


def ground_margin(meshes, decks, rb, step=0.1, frame=FRAME):
    """How far the highest ground (the grass meshes) over the open deck's check (`bridges.checks`: its plan less the
    first and last metre) stands above BRIDGE_GROUND_CLEAR_M under its underside, sampled every `step` metres: the
    check's own grid is 1 m, and finds a sliver of high ground only where a point happens to fall in it."""
    (chk,) = bridges.checks(decks.records(rb), frame)
    pts = validate._grid_in(chk.deck, step)
    along, under = chk.underside
    i = np.argmin(((pts[:, None, :] - along[None, :, :]) ** 2).sum(axis=2), axis=1)
    top = validate._Cover(triangles([m for m in meshes if m.name[:1].isdigit() and "GRASS" in m.name])).top(pts)
    return float(np.nanmax(top - (under[i] - validate.BRIDGE_GROUND_CLEAR_M)))


SPRINGWOOD = (283460.0, 6274076.0)  # a build's coordinates (MGA zone 56): Springwood Road's bridge over a creek


# A cutting about 1.6 m deep: just deep enough for an open deck, its floor within CLEAR_M of the underside, so the
# ground under the whole deck is capped. The terrain's triangles from each abutment's outer corners (at the deck's
# level) stood up to about 0.5 m over the checks' line in a sliver past their first metre while the points under the deck
# nearest the abutment were dropped, and the deck failed on whichever track the checks' 1 m grid fell in that sliver
# (Bass Highway, Huon Highway, 9 Dec 2026).
# Far from the origin, at a build's own coordinates (here Springwood Road's bridge's, MGA zone 56), the terrain's
# Delaunay rounded away enough to join an abutment's outer corner to a point 3 m into the span, and its triangle stood
# 0.8 m over the checks' line (Springwood Road, NSW, 10 Dec 2026: `mesh.terrain_meshes` now triangulates about the
# points' middle).
# On a grade the ground under the deck was capped at each point's nearest row's cap, and the checks read the underside
# at their point's nearest row, so between rows the capped ground stood up to the grade x 1 m nearer the line than the
# cap's 5 cm: 4.1 cm of it left on Summerleas Road's 2% (10 Dec 2026), 2.2 cm on the 5% deck here and 0.6 cm on the
# 8% one. The cap now runs from row to row, held to each row's and its neighbours' lowest (`bridges._Span.held`).
@pytest.mark.parametrize("angle, shift, radius, origin, grade",
                         [(0.0, 0.0, None, None, 0.0), (0.6, 0.25, None, None, 0.0), (0.0, 0.0, 60.0, None, 0.0),
                          (0.0, 0.0, None, SPRINGWOOD, 0.0), (0.0, 0.37, None, None, 0.05),
                          (0.6, 0.0, None, None, -0.08)],
                         ids=["straight", "angled", "curved", "far", "rising", "falling"])
def test_a_just_open_deck_s_ground_is_capped_right_up_to_its_abutments(angle, shift, radius, origin, grade):
    dem = graded(cutting(1.6, centre=200.0 + shift, angle=angle, radius=radius), grade, angle)
    c, sec, plan, decks, rb, meshes, deck_meshes, stats = built(dem=dem, rows=(175, 225), angle=angle, radius=radius,
                                                                origin=origin, grade=grade)
    frame = FRAME if origin is None else LocalFrame(origin[0], origin[1], 0.0)
    (b,) = plan
    assert b["look"] == "open" and b["gap_max_m"] == pytest.approx(1.6, abs=0.01)
    (sp,) = decks.spans
    # The points under the deck kept for the terrain (after the abutments' feet) reach the checks' first and last rows.
    ground = decks.ground(dem if origin is None else far(dem, origin))
    kept = np.vstack([p for p, _ in decks.footprint_points(decks.footprint(rb, None), ground).edges[2:]])
    rows = decks._nearest_rows(sp, kept)
    assert rows.min() == sp.a + 1 and rows.max() == sp.b - 1
    # Nowhere over the deck's check does the ground stand within CLEAR_M of the underside: the whole 5 cm between the
    # cap and the checks' line is left, wherever the checks' grid falls.
    assert ground_margin(meshes, decks, rb, frame=frame) <= -(bridges.CLEAR_M - validate.BRIDGE_GROUND_CLEAR_M) + 1e-6
    data = validate.mesh_nodes(meshes + deck_meshes)
    assert validate.bridge_failures(data, [(0, chk) for chk in bridges.checks(decks.records(rb), frame)]) == {0: []}
    holes, _ = validate.ground_holes(data)
    assert not len(holes), holes[:5]


def test_the_points_under_a_deck_still_keep_clear_of_other_pieces_of_ground():
    # Only the deck's own abutments stopped keeping the points off: another piece (here a patch standing in for a road
    # drawn under the deck) still does, by UNDER_CLEAR_OF_M.
    c, sec, plan, decks, rb, meshes, deck_meshes, stats = built()
    (sp,) = decks.spans
    mid = c["xy"][(sp.a + sp.b) // 2]
    patch = np.array([mid + [-4.0, -20.0], mid + [4.0, -20.0], mid + [4.0, 20.0], mid + [-4.0, 20.0]])
    fp = decks.footprint(rb, mesh.Footprint({"L": np.zeros(N - 1, bool), "R": np.zeros(N - 1, bool)}, [], [patch], []))
    kept = np.vstack([p for p, _ in decks.footprint_points(fp, decks.ground(gully())).edges[2:]])
    assert shapely.distance(shapely.Polygon(patch), shapely.points(kept)).min() >= bridges.UNDER_CLEAR_OF_M - 1e-6
    rows = decks._nearest_rows(sp, kept)
    assert rows.min() == sp.a + 1 and rows.max() == sp.b - 1


def test_a_deck_tried_again_has_its_ground_held_closer_and_no_other_does():
    # Bruce Highway over Bli Bli Road: with the points under the deck kept 1.5 m off the road below, the terrain ran
    # straight from an abutment's top corner down to that road's skirt. Stanley Street East, Brisbane: a shoreline's
    # points on fine ground stood just beside the deck, over its underside's limit (25 Dec 2026).
    c, sec, plan, decks, rb, meshes, deck_meshes, stats = built()
    (sp,) = decks.spans
    k = sp.bridge["id"]
    mid = c["xy"][(sp.a + sp.b) // 2]
    half = 5.0  # a row of points under the deck is 1 m past each side of it
    patch = np.array([mid + [-half, -20.0], mid + [half, -20.0], mid + [half, 20.0], mid + [-half, 20.0]])
    none = {"L": np.zeros(N - 1, bool), "R": np.zeros(N - 1, bool)}
    beside = np.vstack([mid + [0.0, 6.0], mid + [0.0, 40.0]])

    def kept():
        fp = decks.footprint(rb, mesh.Footprint(none, [], [patch], []))
        return np.vstack([p for p, _ in decks.footprint_points(fp, decks.ground(gully())).edges[2:]])

    first = kept()
    assert len(decks.clear_of(beside, only_tight=True)) == 2 and len(decks.clear_of(beside)) == 1
    assert not decks.tighten({k: ["collider_gap"]}) and not decks.tighten({k: ["collider_gap", "ground_above"]})
    assert not decks.tight
    assert decks.tighten({k: ["ground_above"]})
    assert not decks.tighten({k: ["ground_above"]})  # once only
    again = kept()
    off = shapely.distance(shapely.Polygon(patch), shapely.points(again)).min()
    assert bridges.UNDER_CLEAR_OF_TIGHT_M - 1e-6 <= off < bridges.UNDER_CLEAR_OF_M
    assert len(again) > len(first)
    assert len(decks.clear_of(beside, only_tight=True)) == 1


def a_spot_of_ground(decks, rb, row, over=0.0):
    """A small piece of ground `over` m over the deck's underside about its centreline at `row`."""
    e, n = decks.c["xy"][row]
    h = float(rb.h[row, rb.road_cols].min()) - bridges.DECK_DEPTH_M + over
    pos = ac(np.array([[e - 1.5, n - 1.5], [e + 1.5, n - 1.5], [e, n + 1.5]]), np.full(3, h)).astype(np.float32)
    return mesh.Mesh("1GRASS_SPOT", "terrain", pos, np.tile([0.0, 1.0, 0.0], (3, 1)).astype(np.float32),
                     np.zeros((3, 2), np.float32), np.array([[0, 2, 1]]))


def test_a_deck_the_ground_stands_too_near_in_one_spot_is_cut_short_there_not_built_on_the_ground():
    # CityLink's viaduct in Melbourne (28 Dec 2026): three spots 0.2 m under its underside near its far end put all
    # 2 km of it on the ground, with the railway under it drawn across its lanes.
    dem = gully()
    c, sec, plan, decks, rb, meshes, deck_meshes, stats = built(dem)
    (b,) = plan
    k, (a, bb) = b["id"], b["open_rows"]
    ground = meshes + deck_meshes + [a_spot_of_ground(decks, rb, bb - 12)]
    records = decks.records(rb)
    found = bridges.faults(records, ground, FRAME)
    assert found == {k: ["ground_above"]}
    near = bridges.ground_near(records, ground, FRAME)
    assert set(near) == {k} and np.abs(a + near[k] - (bb - 12)).max() <= 2
    assert bridges.ground_near(records, meshes + deck_meshes, FRAME) == {}
    piers = list(b["piers_m"])

    assert not decks.shorten({k: ["collider_gap", "ground_above"]}, near) and b["open_rows"] == [a, bb]
    assert decks.shorten(found, near)
    assert b["look"] == "open" and b["cut_short_from"] == [a, bb]
    p, q = b["open_rows"]
    assert p == a and q < bb - 12 and c["s"][bb - 12] - c["s"][q] >= bridges.SHORTEN_OFF_M - 1.0
    assert b["piers_m"] and set(b["piers_m"]) <= set(piers) and max(b["piers_m"]) <= c["s"][q] - bridges.PIER_END_M
    assert not decks.shorten(found, near)  # once only

    # Built again, the rest of the span is on the ground: no fault, no hole, and the parapets run on over both.
    rb, meshes, deck_meshes, _ = built_again(decks, dem)
    records = decks.records(rb)
    assert bridges.faults(records, meshes + deck_meshes, FRAME) == {}
    assert len(records[0]["deck"]["underside"]) == q - p + 1 and len(records[0]["parapets"]["L"]) == 71
    holes, _ = validate.ground_holes(validate.mesh_nodes(meshes + deck_meshes))
    assert not len(holes), holes[:5]

    # Still wrong: all of it on the ground, as before.
    decks.close({k: ["ground_above"]})
    assert b["look"] == "parapets" and b["on_ground"] == ["ground_above"] and "cut_short_from" not in b


def test_a_deck_with_no_stretch_clear_of_the_ground_is_not_cut_short():
    c, sec, plan, decks, rb, meshes, deck_meshes, stats = built()
    (b,) = plan
    a, bb = b["open_rows"]
    everywhere = np.arange(0, bb - a, 10)
    assert not decks.shorten({b["id"]: ["ground_above"]}, {b["id"]: everywhere})
    assert b["open_rows"] == [a, bb] and "cut_short_from" not in b
    b["arches"] = [{"from_m": 1.0, "to_m": 2.0, "rise_m": 1.0}]  # an arch bridge's arches fill the whole span
    assert not decks.shorten({b["id"]: ["ground_above"]}, {b["id"]: np.array([2])})


def test_a_hole_beside_a_deck_tried_again_is_found():
    c, sec, plan, decks, rb, meshes, deck_meshes, stats = built()
    (sp,) = decks.spans
    k = sp.bridge["id"]
    terrain = [m for m in meshes if m.name.startswith("1GRASS_T")]
    x, z = (float(v) for v in ac(c["xy"][[(sp.a + sp.b) // 2]] + [0.0, 12.0])[0, [0, 2]])
    torn = []
    for m in meshes + deck_meshes:
        if any(m is t for t in terrain):
            centre = m.positions[m.triangles][:, :, [0, 2]].mean(axis=1)
            m = replace(m, triangles=m.triangles[np.hypot(centre[:, 0] - x, centre[:, 1] - z) > 6.0])
        torn.append(m)
    assert bridges.holes_beside(decks, torn, FRAME) == {}  # not tried again: the track's own check looks there
    decks.tighten({k: ["ground_above"]})
    assert bridges.holes_beside(decks, meshes + deck_meshes, FRAME) == {}
    assert bridges.holes_beside(decks, torn, FRAME) == {k: ["hole"]}


def test_a_road_under_an_open_deck_stands_its_skirt_on_the_ground_kept_clear_under_it():
    # Reid Highway under Wanneroo Road (1 Dec 2026): from the DEM alone, its skirt (folded into the terrain with ground
    # classes) stood under the deck's edge above the underside, where the terrain round it was kept clear.
    c, sec, plan, decks, rb, meshes, deck_meshes, stats = built()
    (sp,) = decks.spans
    high = lambda x, y: np.full(np.shape(x), DECK + 1.0)  # noqa: E731 - ground at the deck's level everywhere
    capped = decks.capped(high)
    xy = c["xy"]
    mid = (sp.a + sp.b) // 2
    under = np.array([xy[mid] + [0.0, HALF + 0.5], xy[mid] - [0.0, HALF + 0.5], xy[sp.a + 2]])
    assert (capped(under[:, 0], under[:, 1]) <= sp.cap.max() + 1e-9).all()
    away = np.array([[xy[sp.a - 20, 0], 0.0], [xy[mid, 0], 30.0]])
    assert capped(away[:, 0], away[:, 1]) == pytest.approx(DECK + 1.0)  # beyond the deck, the ground as it is
    # Not raised by the batters, and without an open deck, the sampler itself.
    assert decks.capped(gully())(np.array([150.0]), np.array([0.0])) == pytest.approx(gully()(150.0, 0.0))
    shallow = bridges.Decks(bridges.plan(road(gully(depth=1.0))[0]), *road(gully(depth=1.0)))
    assert shallow.capped(high) is high


def test_the_parapets_colliders_stand_flush_with_their_faces_with_no_gap_and_no_wall_above():
    c, sec, plan, decks, rb, meshes, deck_meshes, stats = built()
    walls = [m for m in deck_meshes if m.name.startswith(bridges.COLLIDER_PREFIX)]
    assert sorted(m.name for m in walls) == ["1WALL_BRIDGE_0L", "1WALL_BRIDGE_0R"]
    assert not any(m.renderable for m in walls)
    for m in walls:
        side = m.name[-1]
        k = rb.road_cols.start - 1 if side == "L" else rb.road_cols.stop
        face = ac(np.column_stack([rb.e[165:236, k], rb.n[165:236, k]]))[:, [0, 2]]
        xz = m.positions[:, [0, 2]].astype(float)
        gap = np.min(np.hypot(*(face[:, None, :] - xz[None, :, :]).transpose(2, 0, 1)), axis=1)
        assert gap.max() < 1e-3  # a vertex on every row of the face
        base = rb.h[165:236, k]
        y = m.positions[:, 1].reshape(-1, 2)
        assert y[:, 0] == pytest.approx(base + bridges.COLLIDER[0], abs=1e-4)
        assert y[:, 1] == pytest.approx(base + bridges.COLLIDER[1], abs=1e-4)
    # The parapet's inner face is the collider's line, and nothing of the deck reaches past its outer face (the
    # abutments' faces, which reach out to the skirt, aside).
    (b,) = plan
    a, bb = b["open_rows"]
    concrete = triangles(deck_meshes, "BRIDGE_0")
    middle = concrete[((concrete[..., 0] > a + 1) & (concrete[..., 0] < bb - 1)).all(axis=1)]
    assert np.abs(middle[..., 2]).max() == pytest.approx(HALF + bridges.KERB_M + bridges.PARAPET_W, abs=1e-3)
    inner = middle.reshape(-1, 3)
    barrier_top = DECK - CROWN * HALF + bridges.KERB_RISE_M + bridges.PARAPET_H
    inner = inner[np.abs(inner[:, 1] - barrier_top) < 0.01]
    assert np.abs(inner[:, 2]).min() == pytest.approx(HALF + bridges.KERB_M, abs=1e-3)
    chk = bridges.checks(decks.records(rb), FRAME)
    assert validate.bridge_failures(validate.mesh_nodes(walls), [(0, chk[0])])[0] == []
    assert validate.bridge_failures(validate.mesh_nodes(walls[:1]), [(0, chk[0])])[0] == ["collider_gap"]


def test_piers_stand_from_below_the_ground_to_the_underside():
    c, sec, plan, decks, rb, meshes, deck_meshes, stats = built()
    (b,) = plan
    assert stats["piers"] == len(b["piers_m"]) >= 1
    concrete = triangles(deck_meshes, "BRIDGE_0").reshape(-1, 3)
    for at in b["piers_m"]:
        under = DECK - CROWN * HALF + bridges.KERB_RISE_M - bridges.DECK_DEPTH_M
        near = concrete[(np.abs(concrete[:, 0] - at) < 1.2) & (concrete[:, 1] < under + 0.01)]  # under the deck
        ground = gully()(np.array([at]), np.array([0.0]))[0]
        assert near[:, 1].min() < ground - 0.3  # buried
        assert near[:, 1].max() == pytest.approx(under, abs=0.01)  # the headstock's top is the underside
        columns = near[near[:, 1] < under - bridges.PIER_HEADSTOCK[0] - 0.01]
        assert len(columns) and np.abs(columns[:, 2]).max() < HALF + bridges.KERB_M  # inside the deck's edges


def test_a_fill_takes_a_1_in_2_batter_from_the_verge():
    dem = gully(depth=3.0, width=16.0)
    c, sec = road(dem, rows=None)
    c["filled"][192:209] = True  # an untagged culvert's fill
    rows = bridges.batter_rows(c, [])
    assert rows[190:212].all() and not rows[100]
    raised = bridges.embanked(dem, c, sec, rows)
    verge_h = DECK - CROWN * HALF - mesh.VERGE_M * mesh.VERGE_FALL
    for off in (2.0, 4.0, 5.0):
        y = HALF + mesh.VERGE_M + off
        h = raised(np.array([200.0, 200.0]), np.array([y, -y]))
        assert h == pytest.approx(np.maximum(verge_h - 0.5 * off, dem(np.array([200.0]), 0)[0]), abs=1e-6)
    assert raised(np.array([100.0]), np.array([20.0]))[0] == dem(np.array([100.0]), 0)[0]  # off the fill: the DEM
    # Not past the road's ends: a fill at the start raises nothing behind it.
    low = gully(depth=3.0, centre=0.0, width=40.0)
    c0, sec0 = road(low, rows=None)
    c0["filled"][:12] = True
    start = bridges.embanked(low, c0, sec0, bridges.batter_rows(c0, []))
    assert start(np.array([-10.0, -10.0]), np.array([0.0, 6.0])) == pytest.approx(low(np.array([-10.0, -10.0]), 0))
    assert start(np.array([1.0]), np.array([6.0]))[0] > low(np.array([1.0]), 0)[0]
    # The ribbon's skirt follows it.
    rb = mesh.build_ribbon(c["xy"], c["z"], c["heading"], c["curvature"], sec["half_left"], sec["half_right"],
                           sec["slope_left"], sec["slope_right"], raised)
    off = rb.n[200, 0] - (HALF + mesh.VERGE_M)
    assert rb.h[200, 0] == pytest.approx(max(verge_h - 0.5 * off, DECK - 3.0), abs=1e-6)


def test_a_fill_over_a_steep_hillside_comes_down_to_the_ground_within_its_reach():
    def hillside(x, y):  # level at the road on the left, falling at 60% on the right
        y = np.asarray(y, float)
        return np.where(y > 0, DECK - 4.0, DECK - 4.0 + 0.6 * y) + 0 * np.asarray(x, float)
    c, sec = road(hillside, rows=None)
    c["filled"][192:209] = True
    raised = bridges.embanked(hillside, c, sec, bridges.batter_rows(c, []))
    off = np.arange(HALF + mesh.VERGE_M, 60.0, 0.5)
    right, left = (raised(np.full(len(off), 200.0), side * off) for side in (-1.0, 1.0))
    ground = hillside(0.0, -off)
    assert right[0] > ground[0] + 4.0 and (right >= ground - 1e-9).all()
    assert (np.abs(np.diff(right)) / 0.5).max() < 1.0  # no cliff where the bank ends, 40 m out: at 1:2 it was 10 m high
    assert right[off >= bridges.BATTER_REACH_M] == pytest.approx(ground[off >= bridges.BATTER_REACH_M])
    verge_h = DECK - CROWN * HALF - mesh.VERGE_M * mesh.VERGE_FALL  # where 1:2 does reach the ground, it's 1:2
    assert left == pytest.approx(np.maximum(verge_h - 0.5 * (off - off[0]), DECK - 4.0))


def test_a_fills_bank_fades_out_along_the_road_but_not_at_an_open_deck():
    def low(x, y):  # 4 m below the road all along
        return np.full(np.shape(x), DECK - 4.0)
    c, sec = road(low, rows=None)
    c["filled"][192:209] = True
    rows = bridges.batter_rows(c, [])
    x = np.arange(180.0, 222.0)
    side = np.full(len(x), HALF + mesh.VERGE_M)
    bank = bridges.embanked(low, c, sec, rows)(x, side) - (DECK - 4.0)
    assert bank[(x >= 192) & (x <= 208)] == pytest.approx(bank.max()) and bank.max() > 3.5
    assert np.abs(np.diff(bank)).max() < 0.7 and bank[0] == bank[-1] == 0  # it was a wall at each end
    held = np.arange(N) > 213  # an open deck from there on: its abutment holds the bank's end
    bank = bridges.embanked(low, c, sec, rows, held=held)(x, side) - (DECK - 4.0)
    assert bank[(x >= 192) & (x <= 213)] == pytest.approx(bank.max()) and bank[x == 214] == 0


# -- meshes, names, budget ---------------------------------------------------------------------------------------------

def test_meshes_are_named_by_surface_and_within_the_budget():
    c, sec, plan, decks, rb, meshes, deck_meshes, stats = built()
    names = {m.name for m in deck_meshes}
    assert {"BRIDGE_0", "BRIDGE_0_U", "BRIDGE_0_RAIL", "1WALL_BRIDGE_0L", "1WALL_BRIDGE_0R", "1ROAD_BK0L",
            "1ROAD_BK0R"} <= names
    for m in deck_meshes:
        m.validate()
        assert np.allclose(np.linalg.norm(m.normals, axis=1), 1.0, atol=1e-3)
        if m.name[:1].isdigit():
            assert sum(k in m.name for k in ("ROAD", "GRASS", "GRAVEL", "WALL")) == 1
    # The bridges over the route's concrete (`core.crossing_roads`): one generic style.
    assert {m.material for m in deck_meshes} == {"kerb", "bridge_concrete", "bridge_soffit", "rail"}
    # A 70 m bridge with two piers: about 60 vertices a metre (parapets, rails and posts, colliders, kerbs, underside).
    assert stats["vertices"] == sum(len(m.positions) for m in deck_meshes) < 70 * 65
    # The underside faces down, the parapets' tops up.
    (u,) = [m for m in deck_meshes if m.name == "BRIDGE_0_U"]
    assert (u.normals[:, 1] < -0.99).all()
    p = u.positions.astype(float)[u.triangles]
    assert (np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])[:, 1] < 0).all()  # wound to face down too


def test_reflectors_stand_on_the_parapets_every_18_m_on_the_furniture_atlas():
    from mapcreator.core import furniture

    c, sec, plan, decks, rb, meshes, deck_meshes, stats = built()
    tex = furniture.atlas([])
    out = bridges.reflectors(decks, rb, FRAME, tex)
    assert {m.material for m in out} == {furniture.MATERIAL, furniture.REFLECTOR_MATERIAL}
    assert all(m.name.startswith("FURNITURE_BRIDGE_") for m in out)
    refl = np.concatenate([m.positions for m in out if m.material == furniture.REFLECTOR_MATERIAL])
    per_side = len(np.arange(166.0, 234.5, bridges.REFLECTOR_SPACING_M))
    assert len(refl) == 2 * per_side * 2 * 4  # two faces each, both sides
    top = DECK - CROWN * HALF + bridges.KERB_RISE_M + bridges.PARAPET_H
    assert refl[:, 1].min() > top


def test_without_bridges_the_ribbon_and_meshes_are_unchanged():
    dem = gully(depth=3.0)
    c, sec = road(dem, rows=None)
    args = (c["xy"], c["z"], c["heading"], c["curvature"], sec["half_left"], sec["half_right"], sec["slope_left"],
            sec["slope_right"], dem)
    plain = mesh.build_ribbon(*args)
    decks = bridges.Decks([], c, sec)
    same = mesh.build_ribbon(*args, **decks.verges())
    assert np.array_equal(plain.h, same.h) and np.array_equal(plain.n, same.n)
    a = mesh.ribbon_meshes(plain, c["s"], FRAME)
    b = mesh.ribbon_meshes(same, c["s"], FRAME, kerb=decks.kerb(), cut=decks.cut(None))
    assert [m.name for m in a] == [m.name for m in b]
    assert all(np.array_equal(x.positions, y.positions) and np.array_equal(x.triangles, y.triangles)
               for x, y in zip(a, b))


def test_layout_intervals_follow_the_layout_s_direction():
    c, sec = road(gully())
    plan = bridges.plan(c)
    assert bridges.layout_intervals(plan, c["s"], False) == [(165.0, 235.0)]
    assert bridges.layout_intervals(plan, c["s"], True) == [(165.0, 235.0)]  # symmetric here: 400 - 235 = 165
    c, sec = road(gully(centre=100.0, width=40.0), rows=(90, 110))
    assert bridges.layout_intervals(bridges.plan(c), c["s"], True) == [(290.0, 310.0)]


def test_a_timing_gate_on_a_bridge_reaches_past_the_kerb_strip():
    from mapcreator.core.layout import GATE_OUTSIDE_EDGE_M, RoadModel, logic_dummies

    c, sec = road(gully(centre=50.0, width=60.0), rows=(30, 80))
    road_model = RoadModel.from_arrays(c["s"], c["xy"], c["z"], c["heading"], c["curvature"], c["grade"],
                                       sec["half_left"], sec["half_right"], sec["slope_left"], sec["slope_right"],
                                       False)
    plain = {d.name: d for d in logic_dummies(road_model, FRAME)}
    wider = [(a, b, bridges.KERB_M) for a, b in bridges.layout_intervals(bridges.plan(c), c["s"], False)]
    gated = {d.name: d for d in logic_dummies(road_model, FRAME, wider=wider)}
    # The start gate is 50 m in, on the bridge: its ends move out past the kerb; the finish gate, off it, stays.
    for side in "LR":
        assert abs(plain[f"AC_AB_START_{side}"].position[2]) == pytest.approx(HALF + GATE_OUTSIDE_EDGE_M)
        assert abs(gated[f"AC_AB_START_{side}"].position[2]) == pytest.approx(
            HALF + GATE_OUTSIDE_EDGE_M + bridges.KERB_M)
        assert gated[f"AC_AB_FINISH_{side}"].position == plain[f"AC_AB_FINISH_{side}"].position


def test_the_road_surface_takes_the_one_closest_below_where_a_road_runs_under_the_deck():
    def node(name, y):
        pos = np.array([[0.0, y, 0.0], [10.0, y, 0.0], [0.0, y, 10.0]], np.float32)
        return {"class": 2, "name": name, "vertices": {"pos": pos}, "indices": np.array([0, 1, 2])}

    road = validate.RoadSurface([node("1ROAD_000", 10.0), node("1ROAD_X000", 2.0), node("1GRASS_T000", 12.0)])
    assert road.height(2.0, 2.0) == pytest.approx(10.0)  # the highest road, never the grass
    assert road.height(2.0, 2.0, below=10.3) == pytest.approx(10.0)  # a spawn or AI point on the deck
    assert road.height(2.0, 2.0, below=5.0) == pytest.approx(2.0)  # a point under the deck: the road below
    assert road.height(2.0, 2.0, below=11.0, within=2.0) == pytest.approx(10.0)
    assert road.height(2.0, 2.0, below=6.0, within=2.0) is None  # a gate's end over the road below: off the road


def test_a_road_drawn_under_the_open_deck_runs_on_under_it_with_no_hole_round_it():
    """With the deck's span out of the footprint (`core.crossing_roads` clips its roads against it), a road under the
    route's bridge is drawn whole, the points under the deck keep off it, and the deck still passes its checks."""
    import math

    from mapcreator.core import crossing_roads as cr

    dem = gully()
    c, sec = road(dem)
    line = [[200.0, d] for d in np.linspace(-150.0, 150.0, 31)]
    under = {"id": 0, "at_m": 200.0, "xy": [200.0, 0.0], "relation": "under", "angle_deg": 90.0, "way_id": 7,
             "highway": "secondary", "name": "Gully Road", "level": 0.0, "bridge": False, "tunnel": False,
             "tags": {"highway": "secondary"}, "line": line, "line_at_m": 150.0,
             "route": {"way_id": 1, "level": 1.0, "bridge": True, "tunnel": False},
             "road": {"line": line, "at_m": 150.0, "ends": ["length", "length"],
                      "ways": [{"way_id": 7, "from_m": 0.0, "to_m": 300.0, "bridge": False, "tunnel": False,
                                "level": 0.0, "highway": "secondary"}]}}
    p = cr.plan([under], c, sec, dem)
    assert p["roads"], p
    plan = bridges.plan(c)
    decks = bridges.Decks(plan, c, sec)
    rb = mesh.build_ribbon(c["xy"], c["z"], c["heading"], c["curvature"], sec["half_left"], sec["half_right"],
                           sec["slope_left"], sec["slope_right"], decks.embanked(dem), **decks.verges())
    extra = decks.footprint(rb, None)
    taken = mesh.terrain_region(rb, 120.0, extra)[1]
    b = cr.build(p, taken, FRAME, dem, skirt=True)
    (piece,) = b.pieces
    faded = sum(abs(float(f["s"][-1] - f["s"][0])) for f in b.fades)  # its far ends fade into the ground
    # Whole, under the deck too.
    assert piece["length_m"] + faded == pytest.approx(p["roads"][0]["length_m"], abs=0.5)
    extra = cr.footprint(extra, b, len(c["s"]))
    assert extra.spans  # the deck's span stays out of the footprint
    ground = decks.ground(dem)
    extra = decks.footprint_points(extra, ground)
    meshes = mesh.ribbon_meshes(rb, c["s"], FRAME, cut=decks.cut(None), kerb=decks.kerb()) + b.meshes
    meshes += mesh.terrain_meshes(rb, 120.0, ground, FRAME, extra=extra)
    deck_meshes, _ = decks.meshes(rb, FRAME, ground)
    road_poly = shapely.Polygon(piece["outline"]).buffer(0)
    mine = np.vstack([np.asarray(pts) for pts, _h in extra.edges[-3:]])  # the abutments' feet and the points under
    assert len(mine) and (np.abs(mine[:, 1]) < 6.0).all()
    assert (shapely.distance(road_poly, shapely.points(mine)) >= bridges.UNDER_CLEAR_OF_M - 1e-6).all()
    around = validate._grid_in(shapely.box(150.0, -30.0, 250.0, 30.0), 0.71)
    covers = validate._Cover(triangles(meshes + deck_meshes))
    assert np.isfinite(covers.top(ac(around)[:, [0, 2]])).all()
    assert validate.bridge_failures(validate.mesh_nodes(meshes + deck_meshes),
                                    [(0, chk) for chk in bridges.checks(decks.records(rb), FRAME)]) == {0: []}
    # Where the two overlap in plan, a point on the deck reads the deck, and one below it the road under it.
    surface = validate.RoadSurface(validate.mesh_nodes(meshes)["nodes"])
    assert surface.height(200.0, 0.0, below=DECK + 0.3) == pytest.approx(DECK, abs=0.01)
    low = surface.height(200.0, 0.0, below=DECK - 5.0)
    assert low is not None and math.isclose(low, DECK - 10.0, abs_tol=0.5)


def skewed_trench(depth=7.0, a=175.0, b=225.0, bank=15.0, skew=0.0):
    """A DEM: level at DECK, with a trench `depth` deep across the road (`road`) between stations `a` and `b`, its
    sides falling over `bank` metres and skewed `skew` radians from square, so one side of the road is still high
    where the other has fallen away."""
    def sample(x, y):
        along = np.asarray(x, float) + np.asarray(y, float) * np.tan(skew)
        return DECK - depth * np.clip(np.minimum(along - a, b - along) / bank, 0.0, 1.0)
    return sample


def road_along(at, skew_deg):
    """A secondary road crossing under the route at station `at`, along a `skewed_trench`'s floor."""
    th = math.radians(90.0 + skew_deg)
    line = [[at + t * math.cos(th), t * math.sin(th)] for t in np.linspace(-150.0, 150.0, 61)]
    return {"id": 0, "at_m": at, "xy": [at, 0.0], "relation": "under", "angle_deg": 90.0 - abs(skew_deg),
            "way_id": 7, "highway": "secondary", "name": "Trench Road", "level": 0.0, "bridge": False, "tunnel": False,
            "tags": {"highway": "secondary"}, "line": line, "line_at_m": 150.0,
            "route": {"way_id": 1, "level": 1.0, "bridge": True, "tunnel": False},
            "road": {"line": line, "at_m": 150.0, "ends": ["length", "length"],
                     "ways": [{"way_id": 7, "from_m": 0.0, "to_m": 300.0, "bridge": False, "tunnel": False,
                               "level": 0.0, "highway": "secondary"}]}}


# A road under the deck near an abutment, where the bank beside the deck is still high: the road's skirt climbs it, and
# a skirt vertex just beside the deck, left on the DEM, stood its quad up to 0.57 m over the checks' line under the
# deck's edge (the ground Summerleas Road's crossing road was thought to leave, 9 Dec 2026). Either of the deck's ends,
# either way skewed; with ground classes the skirt goes with the terrain, and the terrain carried it.
@pytest.mark.parametrize("at, skew", [(192.0, 35.0), (208.0, -35.0), (194.0, 45.0)], ids=["start", "end", "steep"])
@pytest.mark.parametrize("skirt", [True, False], ids=["skirt", "classes"])
def test_a_road_under_the_deck_beside_an_abutment_keeps_its_ground_capped_and_its_surface(at, skew, skirt):
    from mapcreator.core import crossing_roads as cr

    dem = skewed_trench(skew=math.radians(skew))
    c, sec = road(dem, rows=(175, 225))
    p = cr.plan([road_along(at, skew)], c, sec, dem)
    assert p["roads"], p
    plan = bridges.plan(c)
    decks = bridges.Decks(plan, c, sec)
    rb = mesh.build_ribbon(c["xy"], c["z"], c["heading"], c["curvature"], sec["half_left"], sec["half_right"],
                           sec["slope_left"], sec["slope_right"], decks.embanked(dem), **decks.verges())
    extra = decks.footprint(rb, None)
    (sp,) = decks.spans
    taken = mesh.terrain_region(rb, 120.0, extra)[1]
    loose = cr.build(p, taken, FRAME, decks.capped(dem), skirt=skirt)  # as before: not held
    b = cr.build(p, taken, FRAME, decks.capped(dem), skirt=skirt, hold=decks.hold)
    assert b.pieces and [q["rows"] for q in b.pieces] == [q["rows"] for q in loose.pieces]
    # The road itself is as it was, vertex for vertex: only its verges and skirts are lowered, and only beside the deck.
    assert verts(b.meshes, "1ROAD") == verts(loose.meshes, "1ROAD")
    moved_at = []
    for held, was in zip(b.ribbons, loose.ribbons):
        moved = held.h != was.h
        assert (held.h <= was.h).all() and not moved[:, held.road_cols].any()
        moved_at.append(np.column_stack([held.e[moved], held.n[moved]]))
    moved_at = np.vstack(moved_at)
    assert len(moved_at) and shapely.distance(sp.zone, shapely.points(moved_at)).max() < 6.0
    extra = cr.footprint(extra, b, len(c["s"]))
    ground = decks.ground(dem)
    extra = decks.footprint_points(extra, ground)
    meshes = mesh.ribbon_meshes(rb, c["s"], FRAME, skirt=skirt, cut=decks.cut(None), kerb=decks.kerb()) + b.meshes
    meshes += mesh.terrain_meshes(rb, 120.0, ground, FRAME, extra=extra, fold_skirt=not skirt)
    deck_meshes, _ = decks.meshes(rb, FRAME, ground)
    assert ground_margin(meshes, decks, rb) <= -(bridges.CLEAR_M - validate.BRIDGE_GROUND_CLEAR_M) + 1e-6
    data = validate.mesh_nodes(meshes + deck_meshes)
    assert validate.bridge_failures(data, [(0, chk) for chk in bridges.checks(decks.records(rb), FRAME)]) == {0: []}
    around = validate._grid_in(shapely.box(160.0, -30.0, 240.0, 30.0), 0.71)
    assert np.isfinite(validate._Cover(triangles(meshes + deck_meshes)).top(ac(around)[:, [0, 2]])).all()


def test_the_terrain_s_footprint_leaves_the_open_span_out_for_what_runs_under_the_deck():
    """The railways and paths under the route's bridges (`core.rail_and_paths`) and the roads (`core.crossing_roads`)
    keep off `mesh.terrain_region`'s footprint: with the open deck's span out of it, they run on under the deck."""
    dem = gully()
    c, sec = road(dem)
    decks = bridges.Decks(bridges.plan(c), c, sec)
    rb = mesh.build_ribbon(c["xy"], c["z"], c["heading"], c["curvature"], sec["half_left"], sec["half_right"],
                           sec["slope_left"], sec["slope_right"], decks.embanked(dem), **decks.verges())
    before = mesh.terrain_region(rb, 1.0)[1]
    after = mesh.terrain_region(rb, 1.0, decks.footprint(rb, None))[1]
    under = shapely.points([[200.0, 0.0], [200.0, 4.0], [190.0, -2.0]])
    beside = shapely.points([[100.0, 0.0], [300.0, 3.0], [166.0, 0.0]])  # the road on the ground, a closed end
    assert shapely.contains(before, under).all()  # today's embankment
    assert not shapely.contains(after, under).any() and shapely.contains(after, beside).all()


# -- piers keep off what runs under the deck (14 Dec 2026) -------------------------------------------------------------

def test_the_route_s_own_piers_keep_off_every_road_under_its_deck_drawn_or_not():
    s = np.arange(0.0, 121.0)
    gap = np.full(len(s), 6.0)
    before = bridges._piers(s, gap, 10, 110)
    assert before  # a 100 m open span: piers about every 25 m
    c = {"s": s, "xy": np.column_stack([s, np.zeros(len(s))]), "heading": np.zeros(len(s))}
    # A ramp crossing under the deck square to it right where the first pier would stand, 7 m wide by its tags.
    x = before[0]
    ramp = {"relation": "under", "xy": [x, 0.0], "highway": "trunk_link", "tags": {"highway": "trunk_link"},
            "road": {"line": [[x, -60.0], [x, 60.0]]}}
    keep = bridges.pier_keep_out(c, [ramp], half=8.0)
    half = bridges._under_half(ramp)
    ((lo, hi),) = keep
    assert lo == pytest.approx(x - half - bridges.UNDER_PIER_CLEAR_M, abs=0.3)
    assert hi == pytest.approx(x + half + bridges.UNDER_PIER_CLEAR_M, abs=0.3)
    after = bridges._piers(s, gap, 10, 110, keep)
    assert len(after) == len(before) and after[1:] == before[1:]
    assert not (lo <= after[0] <= hi)
    # Nothing under it: the same piers as before.
    assert bridges._piers(s, gap, 10, 110, []) == before


def loop(radius=100.0):
    """A road over `gully` on a bridge and round to the left through 270 degrees, down to pass under it at 200 m, along
    the gully's floor, as a loop ramp does."""
    straight, arc = np.arange(0.0, 300.0), np.arange(0.0, 1.5 * np.pi * radius)
    after = np.arange(0.0, 200.0)
    heading = np.concatenate([np.zeros(300), arc / radius, np.full(200, 1.5 * np.pi)])
    xy = np.vstack([np.column_stack([straight, np.zeros(300)]),
                    np.column_stack([300 + radius * np.sin(arc / radius), radius * (1 - np.cos(arc / radius))]),
                    np.column_stack([np.full(200, 300 - radius), radius - after])])
    n = len(xy)
    c, sec = road(gully(), n=n)
    z = np.interp(np.arange(n), [0, 300, 300 + len(arc) - 60, n], [DECK, DECK, DECK - 10, DECK - 10])
    c |= {"xy": xy, "heading": heading, "curvature": np.gradient(heading), "z": z}
    return c, sec


def test_a_route_that_passes_under_its_own_bridge_has_no_ground_over_it_and_no_pier_on_it():
    c, sec = loop()
    dem, half = gully(), sec["half_left"]
    own = bridges.own_crossings(c, half)
    assert [np.round(r["xy"]).tolist() for r in own] == [[200.0, 0.0]] and own[0]["half_m"] == HALF
    under = np.flatnonzero(bridges.under_stations(c, own))
    assert under.tolist() == [200]  # the deck's station, not the lower road's
    plan = bridges.plan(c, under=bridges.under_stations(c, own), keep_out=bridges.pier_keep_out(c, own, half))
    (b,) = plan
    assert b["piers_m"] and all(abs(p - 200.0) > HALF + bridges.UNDER_PIER_CLEAR_M - 0.5 for p in b["piers_m"])
    decks = bridges.Decks(plan, c, sec)
    rb = mesh.build_ribbon(c["xy"], c["z"], c["heading"], c["curvature"], half, half, sec["slope_left"],
                           sec["slope_right"], decks.embanked(dem), **decks.verges())
    ground = decks.ground(dem)
    extra = decks.footprint_points(decks.footprint(rb, None), ground)
    meshes = mesh.ribbon_meshes(rb, c["s"], FRAME, skirt=False, cut=decks.cut(None), kerb=decks.kerb())
    meshes += mesh.terrain_meshes(rb, 120.0, ground, FRAME, fold_skirt=True, extra=extra)
    grass = validate._Cover(triangles([m for m in meshes if "_T" in m.name], "1GRASS"))
    on_road = ac([[200.0 + d, y] for y in np.arange(-12.0, 12.1, 0.5) for d in (-2.8, 0.0, 2.8)])[:, [0, 2]]
    assert np.isnan(grass.top(on_road)).all()  # the road is a hole in the ground under the deck too
    around = validate._grid_in(shapely.box(185.0, -20.0, 215.0, 20.0), 0.37)
    assert np.isfinite(validate._Cover(triangles(meshes)).top(ac(around)[:, [0, 2]])).all()  # with no gap beside it
    # Only the road below: a deck's edge against its own approach isn't ground under it.
    spans = decks.footprint(rb, None).spans
    found = mesh.under_own_decks(rb, spans)
    assert found.geom_type == "Polygon" and found.bounds[0] > 180.0 and found.bounds[2] < 220.0
