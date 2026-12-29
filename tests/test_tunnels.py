"""The route's own tunnels (`core.tunnels`): the plan (boxes, and those left an open cutting), the ground raised over
the box, the kerb strip in the ribbon, the walls, roof, portals, lid and lights, the walls' colliders, no ground inside
the box and no hole round it, and the CSP lights."""

import math

import numpy as np
import pytest
import shapely

from mapcreator.core import bridges, mesh, package, section, tunnels, validate
from mapcreator.core.scene import LocalFrame

FRAME = LocalFrame(0.0, 0.0, 0.0)
HALF = 3.2
CROWN = section.CROWN
ROAD_Z = 20.0
N = 401


def hill(height=25.0, centre=200.0, width=160.0, angle=0.0):
    """A DEM: level at ROAD_Z, with a ridge across the road `centre` metres along it, `width` across at its foot and
    `height` over the road at its top."""
    def sample(x, y):
        along = np.asarray(x, float) * np.cos(angle) + np.asarray(y, float) * np.sin(angle)
        d = np.clip(1 - np.abs(along - centre) / (width / 2), 0, 1)
        return ROAD_Z + height * np.sin(np.pi / 2 * d) ** 2
    return sample


def flat(x, y):
    """A DEM level with the road: the bare earth over a cut-and-cover tunnel, which LiDAR doesn't see."""
    return np.full(np.shape(x), ROAD_Z)


def road(dem, rows=(170, 230), n=N, angle=0.0):
    """A straight level road at ROAD_Z from the origin, `angle` radians north of east, a station every metre, 6.4 m
    wide, tagged a tunnel on `rows`."""
    s = np.arange(n, dtype=float)
    xy = np.column_stack([s * np.cos(angle), s * np.sin(angle)])
    tunnel = np.zeros(n, bool)
    if rows is not None:
        tunnel[rows[0]:rows[1] + 1] = True
    c = {"s": s, "xy": xy, "heading": np.full(n, angle), "curvature": np.zeros(n), "z": np.full(n, ROAD_Z),
         "z_raw": dem(xy[:, 0], xy[:, 1]), "bridge": np.zeros(n, bool), "filled": tunnel.copy(), "tunnel": tunnel,
         "under": np.zeros(n, bool), "run": np.zeros(n, int), "grade": np.zeros(n)}
    sec = {"half_left": np.full(n, HALF), "half_right": np.full(n, HALF), "slope_left": np.full(n, CROWN),
           "slope_right": np.full(n, CROWN), "style": np.zeros(n, np.int8)}
    return c, sec


def built(dem=None, rows=(170, 230), skirt=True, angle=0.0, mouths=None):
    """Everything the mesh stage builds for the road and its tunnel, in its order."""
    dem = dem or hill(angle=angle)
    c, sec = road(dem, rows, angle=angle)
    plan = tunnels.plan(c, mouths=mouths, names=["Test Road"])
    tun = tunnels.Tunnels(plan, c, sec)
    rb = mesh.build_ribbon(c["xy"], c["z"], c["heading"], c["curvature"], sec["half_left"], sec["half_right"],
                           sec["slope_left"], sec["slope_right"], tun.covered(dem), **tun.verges())
    ground = tun.covered(dem)
    meshes = mesh.ribbon_meshes(rb, c["s"], FRAME, skirt=skirt, kerb=tun.kerb(), shade=tun.shade())
    meshes += mesh.terrain_meshes(rb, 120.0, ground, FRAME, fold_skirt=not skirt)
    box, stats = tun.meshes(rb, FRAME)
    return c, sec, plan, tun, rb, meshes, box, stats


def triangles(meshes, prefix=None):
    out = [m.positions.astype(float)[m.triangles] for m in meshes if prefix is None or m.name.startswith(prefix)]
    return np.concatenate(out) if out else np.zeros((0, 3, 3))


def lowest(tri, xz):
    """The lowest of the triangles (AC axes) over each x/z point, NaN where none is."""
    a, b, c = tri[:, 0, [0, 2]], tri[:, 1, [0, 2]], tri[:, 2, [0, 2]]
    out = np.full(len(xz), np.nan)
    for i, p in enumerate(xz):
        v0, v1, v2 = c - a, b - a, p - a
        den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
        ok = np.abs(den) > 1e-12
        den = np.where(ok, den, 1.0)
        u = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
        v = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
        inside = ok & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
        if inside.any():
            h = tri[:, 0, 1] + u * (tri[:, 2, 1] - tri[:, 0, 1]) + v * (tri[:, 1, 1] - tri[:, 0, 1])
            out[i] = h[inside].min()
    return out


def roof_top():
    return ROAD_Z + tunnels.HEADROOM_M + tunnels.ROOF_M


# -- the plan ----------------------------------------------------------------------------------------------------------

def test_a_tagged_tunnel_is_a_box_with_its_name_length_and_cover():
    c, sec = road(hill())
    (t,) = tunnels.plan(c, names=["Test Road"])
    assert t["rows"] == [170, 230] and t["look"] == "box" and t["left_out"] is None
    assert t["name"] == "Test Road" and t["length_m"] == 60.0
    assert t["cover_max_m"] == pytest.approx(25.0, abs=0.01)


def test_a_short_tunnel_one_near_the_ends_and_one_by_a_mouth_stay_open_cuttings():
    c, sec = road(hill(), rows=(198, 202))
    (t,) = tunnels.plan(c)
    assert t["look"] == "open" and t["left_out"] == "short"
    c, sec = road(hill(centre=30.0), rows=(10, 50))
    assert tunnels.plan(c)[0]["left_out"] == "ends"
    c, sec = road(hill())
    mouths = {"L": np.zeros(N, bool), "R": np.zeros(N, bool)}
    mouths["R"][245:250] = True  # a side road 15 m past the far portal
    (t,) = tunnels.plan(c, mouths=mouths)
    assert t["left_out"] == "mouth"
    assert "open cutting" in tunnels.warning(t) and "20 m" in tunnels.warning(t)
    mouths["R"][:] = False
    mouths["R"][260:265] = True  # 30 m past it: clear
    assert tunnels.plan(c, mouths=mouths)[0]["look"] == "box"


def test_no_tunnel_no_plan_and_the_ribbon_and_meshes_are_unchanged():
    dem = hill()
    c, sec = road(dem, rows=None)
    assert tunnels.plan(c) == []
    tun = tunnels.Tunnels([], c, sec)
    assert not tun
    args = (c["xy"], c["z"], c["heading"], c["curvature"], sec["half_left"], sec["half_right"], sec["slope_left"],
            sec["slope_right"])
    plain = mesh.build_ribbon(*args, dem)
    same = mesh.build_ribbon(*args, tun.covered(dem), **tun.verges())
    assert np.array_equal(plain.h, same.h) and np.array_equal(plain.n, same.n)
    assert tun.covered(dem) is dem


def test_layout_intervals_follow_the_layout_s_direction():
    c, sec = road(hill())
    plan = tunnels.plan(c)
    assert tunnels.layout_intervals(plan, c["s"], False) == [(170.0, 230.0)]
    assert tunnels.layout_intervals(plan, c["s"], True) == [(170.0, 230.0)]  # symmetric here
    c, sec = road(hill(centre=150.0), rows=(120, 180))
    plan = tunnels.plan(c)
    assert tunnels.layout_intervals(plan, c["s"], True) == [(220.0, 280.0)]


# -- the ground --------------------------------------------------------------------------------------------------------

def test_the_ground_over_a_shallow_box_is_raised_to_cover_it_and_falls_away_at_1_in_2():
    c, sec = road(flat)
    plan = tunnels.plan(c)
    ground = tunnels.covered(flat, c, sec, plan)
    least = roof_top() + tunnels.COVER_M
    # Over the box and out to the plateau's edge, the crest; then 1:2 down to the DEM.
    edge = HALF + tunnels.PLATEAU_M
    assert ground(np.array([200.0, 200.0, 200.0]), np.array([0.0, 8.0, -edge])) == pytest.approx([least] * 3)
    assert ground(np.array([200.0]), np.array([edge + 4.0])) == pytest.approx([least - 2.0])
    assert ground(np.array([200.0]), np.array([39.0])) == pytest.approx([max(least - 0.5 * (39 - edge), ROAD_Z)])
    # Past the portals the crest falls at 1:2 along the road until it meets it.
    assert ground(np.array([240.0]), np.array([8.0])) == pytest.approx([least - 5.0])
    reach = (least - ROAD_Z) / tunnels.BATTER
    assert ground(np.array([230.0 + reach + 2.0]), np.array([8.0])) == pytest.approx([ROAD_Z])
    # Never lower than the DEM: a box through a hill keeps the hill.
    c, sec = road(hill())
    deep = tunnels.covered(hill(), c, sec, tunnels.plan(c))
    assert deep(np.array([200.0]), np.array([20.0])) == pytest.approx(hill()(200.0, 20.0))


def test_the_trees_ground_and_the_terrain_s_are_the_same():
    c, sec = road(flat)
    plan = tunnels.plan(c)
    a = tunnels.Tunnels(plan, c, sec).covered(flat)
    b = tunnels.covered(flat, c, sec, plan)
    x, y = np.meshgrid(np.arange(150.0, 260.0, 3.0), np.arange(-30.0, 30.0, 3.0))
    assert np.array_equal(a(x, y), b(x, y))


# -- the box -----------------------------------------------------------------------------------------------------------

def test_the_kerb_strip_replaces_the_verge_in_the_tunnel():
    c, sec, plan, tun, rb, meshes, box, stats = built()
    k = rb.road_cols.start - 1
    edge_h = ROAD_Z - CROWN * HALF
    assert rb.n[200, k] == pytest.approx(HALF + tunnels.KERB_M) and rb.h[200, k] == pytest.approx(edge_h + 0.1)
    assert rb.n[100, k] == pytest.approx(HALF + mesh.VERGE_M)
    kerb = [m for m in box if m.name.startswith("1ROAD_TK")]
    assert sorted(m.name for m in kerb) == ["1ROAD_TK0L", "1ROAD_TK0R"]
    gx = triangles(meshes, "1GRASS_V").mean(axis=1)
    in_box = (gx[:, 0] > 170.5) & (gx[:, 0] < 229.5) & (np.abs(gx[:, 2]) < HALF + tunnels.KERB_M)
    assert not in_box.any()


@pytest.mark.parametrize("dem", [hill(), flat], ids=["hill", "flat"])
def test_the_skirt_and_the_lid_stand_over_the_roof_all_through_the_box(dem):
    c, sec, plan, tun, rb, meshes, box, stats = built(dem=dem)
    rows = slice(170, 231)
    # Every skirt vertex past the first column, and the lid's two edges, at least the roof's top.
    for cols in (slice(0, rb.road_cols.start - 1), slice(rb.road_cols.stop + 1, None)):
        assert (rb.h[rows, cols] >= roof_top() + tunnels.COVER_M - 1e-6).all()
    (lid,) = [m for m in box if m.name == "1GRASS_TUNNEL_0"]
    assert lid.positions[:, 1].min() >= roof_top() + tunnels.COVER_M - 1e-4
    assert (lid.normals[:, 1] > 0.5).all()


@pytest.mark.parametrize("skirt", [True, False])
@pytest.mark.parametrize("angle", [0.0, 0.7])
def test_nothing_of_the_ground_is_inside_the_box_and_there_is_no_hole_round_it(skirt, angle):
    c, sec, plan, tun, rb, meshes, box, stats = built(skirt=skirt, angle=angle)
    tri = triangles([m for m in meshes + box if m.name.startswith("1GRASS")])
    # Points all through the box, between the walls, in AC axes.
    along, across = np.meshgrid(np.arange(170.5, 229.6, 0.7), np.arange(-HALF - tunnels.KERB_M + 0.05,
                                                                       HALF + tunnels.KERB_M - 0.04, 0.37))
    e = along.ravel() * math.cos(angle) - across.ravel() * math.sin(angle)
    n = along.ravel() * math.sin(angle) + across.ravel() * math.cos(angle)
    low = lowest(tri, FRAME.to_ac(e, n, np.zeros(len(e)))[:, [0, 2]])
    # Every point is under the lid, and no ground lower than the roof's top over any of them.
    assert np.isfinite(low).all() and (low >= roof_top()).all()
    holes, looked = validate.ground_holes(validate.mesh_nodes(meshes + box))
    assert looked > 0 and len(holes) == 0


def test_the_walls_stand_on_the_kerbs_edges_up_to_the_roof_with_colliders_their_full_height():
    c, sec, plan, tun, rb, meshes, box, stats = built()
    for side, sign in (("L", 1.0), ("R", -1.0)):
        (coll,) = [m for m in box if m.name == f"1WALL_TUNNEL_0{side}"]
        assert not coll.renderable
        p = coll.positions.astype(float)
        # AC axes: x east, z = -north; the face is on the kerb's outer edge, the whole length of the box.
        assert -p[:, 2] == pytest.approx(np.full(len(p), sign * (HALF + tunnels.KERB_M)), abs=1e-4)
        assert p[:, 0].min() == pytest.approx(170.0) and p[:, 0].max() == pytest.approx(230.0)
        kerb_h = ROAD_Z - CROWN * HALF + tunnels.KERB_RISE_M
        assert p[:, 1].min() == pytest.approx(kerb_h - tunnels.COLLIDER_BELOW_M, abs=1e-4)
        assert p[:, 1].max() == pytest.approx(ROAD_Z + tunnels.HEADROOM_M, abs=1e-4)
    (u,) = [m for m in box if m.name == "TUNNEL_0_U"]
    assert (u.normals[:, 1] < -0.99).all()
    assert u.positions[:, 1] == pytest.approx(np.full(len(u.positions), ROAD_Z + tunnels.HEADROOM_M), abs=1e-4)
    t = u.positions.astype(float)[u.triangles]
    assert (np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])[:, 1] < 0).all()


def test_each_portal_s_headwall_shares_the_ribbon_s_vertices_on_its_row_and_faces_out():
    c, sec, plan, tun, rb, meshes, box, stats = built()
    concrete = [m for m in box if m.name == "TUNNEL_0_PORTALS"]
    pts = {tuple(v) for m in concrete for v in m.positions.astype(np.float32).tolist()}
    kl, kr = rb.road_cols.start - 1, rb.road_cols.stop
    for row in (170, 230):
        cols = [kl - 1, kl, kr, kr + 1]
        ring = FRAME.to_ac(rb.e[row, cols], rb.n[row, cols], rb.h[row, cols]).astype(np.float32)
        assert all(tuple(v) in pts for v in ring.tolist())
    # Facing out of the tunnel: west at its first portal, east at its last.
    m = concrete[0]
    nrm = m.normals.astype(float)
    x = m.positions[:, 0]
    portal = np.abs(nrm[:, 0]) > 0.99
    assert (nrm[portal & (x < 171.0), 0] < 0).all() and (nrm[portal & (x > 229.0), 0] > 0).all()
    # The headwall covers the cross-section over the opening, from the roof up to the lid: no gap to see through.
    for row in (170, 230):
        tri = triangles(concrete)
        on_row = np.abs(tri[:, :, 0] - row).max(axis=1) < 1e-3
        faces = tri[on_row]
        area = 0.5 * np.abs(np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])[:, 0]).sum()
        lid_h = float(min(rb.h[row, kl - 1], rb.h[row, kr + 1]))
        expect_min = (lid_h - (ROAD_Z + tunnels.HEADROOM_M)) * 2 * (HALF + tunnels.KERB_M)
        assert area > expect_min


def test_lights_every_10_m_on_the_roof_and_the_meshes_names_and_materials():
    c, sec, plan, tun, rb, meshes, box, stats = built()
    names = {m.name for m in box}
    assert {"TUNNEL_0", "TUNNEL_0_U", "TUNNEL_0_PORTALS", "TUNNEL_0_LIGHTS", "1GRASS_TUNNEL_0", "1WALL_TUNNEL_0L",
            "1WALL_TUNNEL_0R", "1ROAD_TK0L", "1ROAD_TK0R"} == names
    assert {m.material for m in box} == {"bridge_concrete", "bridge_soffit", "tunnel_light", "grass", "kerb", "rail"}
    for m in box:
        m.validate()
        assert np.allclose(np.linalg.norm(m.normals, axis=1), 1.0, atol=1e-3)
        if m.name[:1].isdigit():
            assert sum(k in m.name for k in ("ROAD", "GRASS", "GRAVEL", "WALL")) == 1
    (lights,) = [m for m in box if m.name == "TUNNEL_0_LIGHTS"]
    assert stats["lights"] == len(np.arange(175.0, 229.4, 10.0)) == 6
    assert len(lights.positions) == 6 * 24  # a box each (`decks.box`: six faces of four)
    assert lights.positions[:, 1].max() == pytest.approx(ROAD_Z + tunnels.HEADROOM_M, abs=1e-4)
    # Each fitting's vertices within CSP's grouping distance, and fittings further apart than it.
    p = lights.positions.astype(float).reshape(6, 24, 3)
    spread = np.linalg.norm(p - p.mean(axis=1, keepdims=True), axis=2).max()
    assert spread * 2 < tunnels.LIGHT_CLUSTER_M < tunnels.LIGHT_SPACING_M - tunnels.LIGHT_SIZE[0]
    assert stats["boxes"] == 1 and plan[0]["lights"] == 6


def test_merged_verges_take_the_bridges_and_the_tunnels_kerb_strips_together():
    n = 10
    a = {"verge_l": (np.where(np.arange(n) < 3, 1.0, np.nan), np.full(n, 0.1)),
         "verge_r": (np.full(n, np.nan), np.full(n, 0.1))}
    b = {"verge_l": (np.where(np.arange(n) > 6, 1.0, np.nan), np.full(n, 0.1)),
         "verge_r": (np.where(np.arange(n) > 6, 1.0, np.nan), np.full(n, 0.1))}
    m = tunnels.merged_verges(a, b)
    assert np.isfinite(m["verge_l"][0]).sum() == 6 and np.isfinite(m["verge_r"][0]).sum() == 3


# -- CSP ---------------------------------------------------------------------------------------------------------------

def test_the_lights_are_a_csp_light_series_on_at_all_times_and_the_fittings_glow():
    text = package.ext_config_ini(grass_materials=["grass"], road_materials=["road"], version="0",
                                  tunnel_lights=True)
    sections = validate.ini_sections(text)
    names = [n for n, _ in sections]
    (series,) = [v for n, v in sections if n.startswith("LIGHT_SERIES_")]
    assert series["MATERIALS"] == tunnels.LIGHT_MATERIAL and series["CONDITION"] == tunnels.LIGHT_CONDITION
    (cond,) = [v for n, v in sections if n.startswith("CONDITION_") and v.get("NAME") == tunnels.LIGHT_CONDITION]
    assert cond["INPUT"] == "ONE"
    adj = [v for n, v in sections if n.startswith("MATERIAL_ADJUSTMENT_") and v["MATERIALS"] == tunnels.LIGHT_MATERIAL]
    assert len(adj) == 1 and adj[0]["KEY_0"] == "ksEmissive" and adj[0]["CONDITION"] == tunnels.LIGHT_CONDITION
    assert names.index(next(n for n in names if n.startswith("CONDITION_"))) < names.index(
        next(n for n in names if n.startswith("LIGHT_SERIES_")))
    without = package.ext_config_ini(grass_materials=["grass"], road_materials=["road"], version="0")
    assert "LIGHT_SERIES" not in without and tunnels.LIGHT_CONDITION not in without


def test_the_road_under_the_roof_is_its_own_chunks_and_csp_turns_the_sky_light_down_inside():
    c, sec, plan, tun, rb, meshes, box, stats = built()
    road = [m for m in meshes if m.name.startswith("1ROAD_")]
    inside = [m for m in road if m.name.startswith(f"1ROAD_{mesh.SHADED_PREFIX}")]
    assert inside
    for m in road:  # every chunk is all under the roof (rows 170 to 230, x = row) or all outside it
        x = m.positions[:, 0].astype(float)
        if m in inside:
            assert x.min() >= 170.0 - 1e-3 and x.max() <= 230.0 + 1e-3
        else:
            assert x.max() <= 170.0 + 1e-3 or x.min() >= 230.0 - 1e-3
    # The inside chunks together cover the box end to end.
    xs = np.concatenate([m.positions[:, 0] for m in inside]).astype(float)
    assert abs(xs.min() - 170.0) < 1e-3 and abs(xs.max() - 230.0) < 1e-3
    names = [m.name for m in meshes + box]
    picked = tunnels.inside_meshes(names)
    assert set(picked) == {m.name for m in inside} | {"TUNNEL_0", "TUNNEL_0_U", "1ROAD_TK0L", "1ROAD_TK0R"}
    text = package.ext_config_ini(grass_materials=["grass"], road_materials=["road"], version="0",
                                  tunnel_lights=True, tunnel_inside=picked)
    (rep,) = [v for n, v in validate.ini_sections(text) if n.startswith("SHADER_REPLACEMENT_")]
    assert [n.strip() for n in rep["MESHES"].split(",")] == picked
    assert rep["PROP_0"] == f"ksAmbient, {tunnels.INSIDE_AMBIENT:g}"
    without = package.ext_config_ini(grass_materials=["grass"], road_materials=["road"], version="0")
    assert "SHADER_REPLACEMENT" not in without


def test_a_road_without_a_tunnel_is_chunked_as_before():
    style = np.zeros(701, dtype=np.int8)
    assert mesh.road_chunks(style, 200, np.zeros(700, bool)) == mesh.road_chunks(style, 200)
    shade = np.zeros(700, bool)
    shade[250:300] = True
    assert mesh.road_chunks(style, 200, shade) == [(0, 200), (200, 250), (250, 300), (300, 500), (500, 700)]


# -- the mesh stage ----------------------------------------------------------------------------------------------------

class _Dem:
    resolution_m = 2.0

    def __init__(self, dem, origin):
        self.dem, self.origin = dem, origin

    def load_corridor(self, *args, **kwargs):
        pass

    def sample(self, x, y):
        return self.dem(np.asarray(x, float) - self.origin[0], np.asarray(y, float) - self.origin[1])


class _Region:
    epsg = 28355
    grass = buildings = None
    speed_limits = None
    bridge_register = None
    bridge_register_attribution = None
    speed_limits_attributions = {}

    def __init__(self, dem):
        self.dem = dem

    def elevation(self, settings):
        return self.dem

    def to_lonlat(self):
        from pyproj import Transformer

        return Transformer.from_crs(28355, 4326, always_xy=True)


def _stage_work(tmp_path, dem, rows=(170, 230)):
    from mapcreator.pipeline import route_stage, section_stage
    from mapcreator.pipeline.workdir import WorkDir

    origin = np.array([520_000.0, 5_250_000.0])
    work = WorkDir(tmp_path / "work")
    c, sec = road(dem, rows)
    c["xy"] = c["xy"] + origin
    c["fine"] = np.ones(N, bool)
    sec["superelevation"] = np.zeros(N)
    np.savez_compressed(work.stage("02_profile") / "centreline.npz", **c)
    np.savez_compressed(work.stage(section_stage.STAGE) / "section.npz", **sec)
    work.write_json(route_stage.STAGE, "runs.json", [{"tags": {"highway": "secondary", "name": "Test Road"},
                                                     "from_m": 0.0, "to_m": float(N - 1)}])
    return work, _Region(_Dem(dem, origin))


@pytest.mark.parametrize("dem", [hill(), flat], ids=["hill", "flat"])
def test_the_mesh_stage_builds_the_box_with_no_hole_and_records_it(tmp_path, monkeypatch, dem):
    from mapcreator import config
    from mapcreator.core.scene import Scene
    from mapcreator.job import Job, Waypoint
    from mapcreator.pipeline import mesh_stage, validate_stage

    work, region = _stage_work(tmp_path, dem)
    monkeypatch.setattr(mesh_stage, "job_region", lambda waypoints: region)
    job = Job(track_id="t", waypoints=[Waypoint(lon=147.30, lat=-42.80), Waypoint(lon=147.31, lat=-42.80)])
    out = mesh_stage.run(job, config.load(), work)
    assert out["tunnels"]["boxes"] == 1 and out["tunnels"]["lights"] == 6
    (t,) = mesh_stage.built_tunnels(work)
    assert t["look"] == "box" and t["name"] == "Test Road" and t["lights"] == 6
    scene = Scene.load(work.root / mesh_stage.STAGE)
    names = {m.name for m in scene.meshes}
    assert {"TUNNEL_0", "TUNNEL_0_U", "TUNNEL_0_PORTALS", "TUNNEL_0_LIGHTS", "1GRASS_TUNNEL_0", "1WALL_TUNNEL_0L"} <= names
    assert any(n.startswith(f"1ROAD_{mesh.SHADED_PREFIX}") for n in names)  # the road under the roof, on its own
    assert scene.materials[tunnels.LIGHT_MATERIAL].texture == tunnels.LIGHT_TEXTURE
    holes, looked = validate.ground_holes(validate.mesh_nodes(scene.meshes))
    assert looked > 0 and len(holes) == 0
    # No guide post or guard rail in the box.
    frame = scene.frame
    for m in scene.meshes:
        if m.name.startswith(("FURNITURE", "RAIL_", "1WALL_RAIL")):
            e, n, _ = frame.from_ac(m.positions.astype(float))
            along = e - 520_000.0
            assert not ((along > 170.0) & (along < 230.0)).any(), m.name
    assert validate_stage.tunnel_notes(work) == []


def test_a_tunnel_left_open_is_a_build_warning(tmp_path, monkeypatch):
    from mapcreator import config
    from mapcreator.job import Job, Waypoint
    from mapcreator.pipeline import mesh_stage, validate_stage

    work, region = _stage_work(tmp_path, hill(), rows=(198, 202))
    monkeypatch.setattr(mesh_stage, "job_region", lambda waypoints: region)
    job = Job(track_id="t", waypoints=[Waypoint(lon=147.30, lat=-42.80), Waypoint(lon=147.31, lat=-42.80)])
    out = mesh_stage.run(job, config.load(), work)
    assert "tunnels" not in out
    assert not any("TUNNEL" in m for m in out["by_kind"])
    (note,) = validate_stage.tunnel_notes(work)
    assert note == ("Test Road at 0.20 km (4 m) is built as an open cutting, not a covered tunnel: it's shorter than "
                    "6 m.")


def test_no_barrier_of_a_race_track_stands_inside_its_tunnel_or_in_its_walls():
    from mapcreator.pipeline import race_track

    *_, meshes, box, _ = built()
    taken = race_track._crossing([*meshes, *box], FRAME)
    beside = HALF + tunnels.KERB_M
    assert taken.contains(shapely.box(172, -beside, 228, beside))  # rows 170 to 230 are the tunnel
    assert taken.contains(shapely.box(172, beside, 228, beside + 0.8))
    assert not taken.intersects(shapely.box(0, -20, 165, 20))
