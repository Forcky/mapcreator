"""The country past the edge of the track's own ground (`core.far_ground`), and how the stages build and dress it."""

from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from mapcreator.core import far_ground, grass, mesh, reach
from mapcreator.core.scene import LocalFrame, Material, Mesh, Scene
from mapcreator.pipeline import scenery_stage, track_stage, validate_stage
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.providers.esa import worldcover
from mapcreator.providers.ga import dem_s

E0, N0 = 500_000.0, 5_400_000.0
FRAME = LocalFrame(E0, N0, 0.0)


def flat(e, n):
    return np.zeros(np.shape(np.atleast_1d(e)))


def road(length=2000.0):
    x = np.arange(0.0, length + 1)
    return np.column_stack([E0 + x, np.full(len(x), N0)])


@pytest.mark.parametrize("out_m", [1200.0, 1600.0, 1601.0, 1687.0, 1689.0])
def test_it_is_there_where_its_coarse_ring_has_no_room(out_m):
    far = far_ground.plan(road(), flat, flat, out_m=out_m)
    assert np.isfinite(far.height(E0 + 500, N0 + out_m - 200.0)).all()


def test_it_starts_under_the_tracks_own_ground_and_reaches_out():
    def hills(e, n):
        return 40.0 * np.sin((np.asarray(e) - E0) / 700.0)

    xy = road()
    far = far_ground.plan(xy, hills, hills, out_m=3000.0, trees=lambda e, n: np.asarray(n) > N0 + 1500,
                          town=lambda e, n: np.asarray(e) > E0 + 2500, water=lambda e, n: np.asarray(n) < N0 - 1500)
    c = far.pts[far.tri].mean(axis=1)
    d = shapely.distance(shapely.LineString(xy), shapely.points(c))
    assert d.min() >= reach.TERRAIN_M - far_ground.TUCK_M - 1.0 and d.max() > 2800.0
    assert set(far.kind) == set(far_ground.MATERIALS)
    e, n = E0 + 1000, N0 + 2000
    assert far.height(e, n)[0] == pytest.approx(hills(e, n), abs=3.0)
    ms = far_ground.meshes(far, FRAME)
    assert sum(len(m.triangles) for m in ms) == len(far.tri)
    for m in ms:
        m.validate()
        p, t = m.positions.astype(float), m.triangles
        assert (np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])[:, 1] >= 0).all()
        assert not m.cast_shadows and not m.name[:1].isdigit()  # never physics


def test_a_woods_edge_is_finer_than_the_lattice_near_the_track():
    def wood(e, n):
        return np.asarray(n) - N0 > 1100 + 150 * np.sin(np.asarray(e) / 130.0)

    far = far_ground.plan(road(), flat, flat, out_m=3000.0, trees=wood)
    corner = far.pts[far.tri]
    c = corner.mean(axis=1)
    near = shapely.distance(shapely.LineString(road()), shapely.points(c)) < far_ground.FINE_TO_M - far_ground.COARSE_M
    side = np.linalg.norm(corner - np.roll(corner, -1, axis=1), axis=2).max(axis=1)
    beside = near & (np.abs(c[:, 1] - N0 - 1100 - 150 * np.sin(c[:, 0] / 130.0)) < 5.0)
    assert beside.sum() > 20 and side[beside].max() <= far_ground.EDGE_M
    open_ground = near & (c[:, 1] < N0)
    assert np.median(side[open_ground]) > far_ground.EDGE_M  # no finer than before elsewhere
    area = shapely.area(shapely.polygons(corner))
    right = (far.kind == far_ground.TREES) == wood(c[:, 0], c[:, 1])
    assert np.average(right[near], weights=area[near]) > 0.99


def test_where_the_elevation_model_ends_is_the_sea():
    """The land cover's files stop at the coast's too, so its own word for water isn't enough out there."""
    def coast(e, n):
        return np.where(np.asarray(n) > N0 - 1000, 20.0, np.nan)

    far = far_ground.plan(road(), coast, coast, out_m=3000.0)
    c = far.pts[far.tri].mean(axis=1)
    sea = c[:, 1] < N0 - 1000 - far_ground.COARSE_M
    assert sea.any() and (far.kind[sea] == far_ground.WATER).all() and (far.kind[c[:, 1] > N0] == far_ground.OPEN).all()
    assert np.allclose(far.h[far.pts[:, 1] < N0 - 1000], 0.0)
    level = np.ptp(far.h[far.tri[far.kind == far_ground.WATER]], axis=1) == 0
    assert level.mean() > 0.98  # the sea doesn't climb to the first point on land


def test_the_sea_is_level_up_to_the_tracks_own_water_and_land_tucks_under_its_ground():
    """Lowered there like the land, it left a gap under the open edge of the track's own water: from a road round a bay,
    a bright line of sky right across the sea."""
    def coast(e, n):
        return np.where(np.asarray(n) > N0 - 300, 20.0, np.nan)

    far = far_ground.plan(road(), coast, coast, out_m=3000.0)
    d = shapely.distance(shapely.LineString(road()), shapely.points(far.pts))
    rim = np.abs(d - (reach.TERRAIN_M - far_ground.TUCK_M)) < 0.5
    sea = far.pts[:, 1] < N0 - 300 - far_ground.COARSE_M
    assert (rim & sea).sum() > 10 and np.allclose(far.h[sea], 0.0)
    land = rim & (far.pts[:, 1] > N0)
    assert land.sum() > 10 and np.allclose(far.h[land], 20.0 - far_ground.SINK_M)


def test_across_a_gorge_it_never_stands_above_the_edge_of_the_tracks_ground():
    """A creek at the edge and a wall of rock behind it: a triangle straight up from under the creek stood clear of it, and
    the sky showed below."""
    def gorge(e, n):
        d = shapely.distance(shapely.LineString(road()), shapely.points(np.column_stack([np.ravel(e), np.ravel(n)])))
        bumps = 6.0 * np.sin(np.ravel(e) / 15.0)  # along the edge too
        return (100.0 + bumps + 2.5 * np.maximum(d - reach.TERRAIN_M, 0.0)).reshape(np.shape(e))

    far = far_ground.plan(road(), gorge, gorge, out_m=3000.0)
    edge = shapely.LineString(road()).buffer(reach.TERRAIN_M).exterior
    q = shapely.get_coordinates(shapely.line_interpolate_point(edge, np.arange(0.0, edge.length, 3.0)))
    above = far.height(*q.T) - gorge(*q.T)
    assert np.isfinite(above).all() and above.max() < 0.0


def test_no_strip_is_bare_where_the_tracks_ground_stops_short_of_its_reach():
    """Its triangles are between points a lattice apart: past the last row that fits, sky showed through the hill."""
    def slope(e, n):
        return 0.6 * (np.asarray(n, float) - N0)

    far = far_ground.plan(road(), slope, slope, out_m=3000.0)
    for short in (1.0, 16.0, mesh.OUTER_LATTICE_M):
        edge = shapely.LineString(road()).buffer(reach.TERRAIN_M - short).exterior
        q = shapely.get_coordinates(shapely.line_interpolate_point(edge, np.arange(0.0, edge.length, 7.0)))
        c = far.pts[far.tri]
        under = shapely.STRtree(shapely.polygons(c)).query(shapely.points(q), predicate="intersects")[0]
        assert len(np.unique(under)) == len(q)
        assert (far.height(*q.T) < slope(*q.T)).all()


def test_a_speck_takes_after_what_is_round_it():
    spot = np.array([E0 + 1000, N0 + 2500])

    def pond(e, n):
        return np.hypot(np.asarray(e) - spot[0], np.asarray(n) - spot[1]) < 75.0

    assert set(far_ground.plan(road(), flat, flat, out_m=3000.0, water=pond).kind) == {far_ground.OPEN}


def test_the_drawn_textures_repeat_without_a_seam():
    town = np.asarray(far_ground.texture(far_ground.TOWN), float).mean(axis=2)
    inside = np.abs(np.diff(town, axis=1)).mean()
    assert np.abs(town[:, 0] - town[:, -1]).mean() < 2 * inside
    assert town.std() > 10  # roofs, gardens and streets, not one flat colour


# ----- the stages -----

class Raster:
    """Stands in for a national raster: flat ground, or one class of land cover."""

    def __init__(self, *a, overview=0):
        pass

    def load_corridor(self, line, buffer_m):
        assert buffer_m >= far_ground.OUT_M

    sample = staticmethod(flat)

    def classes(self, e, n):
        return np.full(np.shape(e), worldcover.BUILT)


def broken(*a, **k):
    raise OSError("down")


def country(monkeypatch, dem=Raster, cover=Raster):
    monkeypatch.setattr(far_ground, "OUT_M", 2000.0)
    monkeypatch.setattr(dem_s, "GaDemS", dem)
    monkeypatch.setattr(worldcover, "WorldCover", cover)
    xy, credits = road(), []
    found, meshes, summary = scenery_stage._far_country(
        SimpleNamespace(epsg=28355), SimpleNamespace(cache_dir=None), {"xy": xy}, SimpleNamespace(sample=flat), FRAME,
        credits)
    return found, meshes, summary, credits


def test_every_track_gets_it_and_credits_its_sources(monkeypatch):
    found, meshes, summary, credits = country(monkeypatch)
    assert found is not None and {m.material for m in meshes} == {far_ground.TOWN}
    assert summary["triangles"] == sum(len(m.triangles) for m in meshes) and summary["share"][far_ground.TOWN] == 1.0
    assert credits == [worldcover.LAND_COVER, dem_s.ATTRIBUTION]


def test_from_a_mountain_road_the_land_goes_on_to_the_horizon(monkeypatch):
    """From Hobart's Pinnacle Road the far shore was sky, well below the horizon (Dec 2026)."""
    xy = road()
    far = far_ground.plan(xy, flat, flat, horizon_m=far_ground.HORIZON_M)
    c = far.pts[far.tri].mean(axis=1)
    d = shapely.distance(shapely.LineString(xy), shapely.points(c))
    assert d.max() > far_ground.HORIZON_M - 1500.0 and (d[far.horizon] > far_ground.OUT_M - 50.0).all()
    assert far.horizon.sum() < 20_000  # it's seen from kilometres off: no need of more
    assert np.isfinite(far.height(E0 + 1000 + 30_000, N0 + 5000)).all()  # no hole between its rings
    ms = far_ground.meshes(far, FRAME)
    assert sum(len(m.triangles) for m in ms) == len(far.tri)
    ring = [m for m in ms if m.name.startswith(far_ground.HORIZON_NAME)]
    assert sum(len(m.triangles) for m in ring) == far.horizon.sum() and not any(m.cast_shadows for m in ring)
    # The stage reads the sources' own smaller copies for it, and does without where they can't be read.
    assert country(monkeypatch)[2]["reach_m"] == far_ground.HORIZON_M

    def near_only(*a, overview=0):
        return broken() if overview else Raster()

    _, meshes, summary, _ = country(monkeypatch, dem=near_only)
    assert summary["reach_m"] == far_ground.OUT_M and {m.material for m in meshes} == {far_ground.TOWN}


def test_past_some_distance_the_coarse_source_is_asked():
    at = far_ground.past(road(), 3000.0, lambda e, n: np.full(np.shape(e), 1.0), lambda e, n: np.full(np.shape(e), 2.0))
    assert at(np.array([E0, E0]), np.array([N0 + 2900.0, N0 + 3100.0])).tolist() == [1.0, 2.0]


def test_a_source_that_is_down_costs_the_skyline_or_its_colours_and_not_the_track(monkeypatch):
    found, meshes, summary, credits = country(monkeypatch, dem=broken)
    assert (found, meshes, credits) == (None, [], []) and summary["source"] == "unavailable"
    found, meshes, summary, credits = country(monkeypatch, cover=broken)
    assert {m.material for m in meshes} == {far_ground.OPEN} and credits == [dem_s.ATTRIBUTION]


def test_the_report_says_when_distant_land_was_left_out(monkeypatch, tmp_path):
    def near_only(*a, overview=0):
        return broken() if overview else Raster()

    work = WorkDir(tmp_path)
    assert validate_stage.far_ground_notes(work) == []  # a scenery stage run before it said
    for dem, says in ((Raster, []), (broken, ["The land past the track's own ground isn't drawn"]),
                      (near_only, ["The land over 2 km off isn't drawn"])):
        work.write_json(scenery_stage.STAGE, scenery_stage.FAR_GROUND, country(monkeypatch, dem=dem)[2])
        assert [note.split(":")[0] for note in validate_stage.far_ground_notes(work)] == says


def own_scene():
    """The track's own ground: a large triangle of pasture, a small one of forest, and a lake."""
    def tri(name, material, size):
        return Mesh(name, material, np.array([[0, 0, 0], [0, 0, size], [size, 0, 0]], np.float32),
                    np.tile(np.float32([0, 1, 0]), (3, 1)), np.zeros((3, 2), np.float32), np.array([[0, 1, 2]]))

    return Scene(FRAME, [tri("1GRASS_T000", "terrain_canopy", 500), tri("1GRASS_T001", "terrain", 100),
                         tri("WATER_0", "water", 50)],
                 {"terrain_canopy": Material("terrain_canopy", "ground_canopy"), "terrain": Material("terrain", "ground_short"),
                  "water": Material("water", "water")}, textures={"water": "/lake.png"})


@pytest.mark.parametrize("look, woods", [(grass.TASMANIA, "ground_canopy"), (grass.TEMPERATE, "ground_canopy"),
                                         (grass.ARID, "ground_scrub_red"), (grass.SAVANNA_LOOK, "ground_savanna")])
def test_it_is_dressed_as_the_tracks_own_country_is(look, woods):
    own = own_scene()
    far = Scene(FRAME, [], {n: far_ground.material(n) for n in far_ground.MATERIALS},
                textures={far_ground.WATER: "/far.png"})
    track_stage._match_far_ground([own, far], look)
    got = {n: m.texture for n, m in far.materials.items()}
    assert got == {far_ground.OPEN: "ground_short", far_ground.TREES: woods, far_ground.TOWN: far_ground.TOWN,
                   far_ground.WATER: "water"}
    water = far.materials[far_ground.WATER]
    assert water.name == far_ground.WATER and water.properties == track_stage.MATERIAL_PROPS["water"]
    assert far.textures["water"] == "/lake.png"
