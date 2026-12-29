"""The mainland's ground classes (`core.landcover`, MAINLAND_GRASS research, Q1-Q13 answered 29 Nov 2026): NVIS
subgroups to classes, CLUM's land use on cleared land, WorldCover at 10 m, the arid look, the alpine rule, the cut
batters' DEM gate, the fallback without CLUM, and the three looks' atlases and Grass FX."""

import json
import logging
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
import shapely
from pyproj import Transformer
from rasterio.transform import from_origin

from mapcreator import regions
from mapcreator.core import grass, grassfx, landcover, package, textures, validate
from mapcreator.core.grass import (ALPINE, BARE, BARE_RED, CHENOPOD, CHENOPOD_W, CROP, FOREST, HEATH, HUMMOCK,
                                   HUMMOCK_W, MULGA, PASTURE, PASTURE_DRY, ROUGH, SALT, SCRUB_RED, TUSSOCK, WET,
                                   WOODLAND)
from mapcreator.pipeline import mesh_stage, track_stage
from mapcreator.providers.abares import clum
from mapcreator.providers.dcceew import nvis
from mapcreator.providers.silo import dry_country

TREE, SHRUB, GRASS_WC, CROP_WC, BUILT, BARE_WC, WATER_WC, WETLAND, MOSS = 10, 20, 30, 40, 50, 60, 80, 90, 100


def _classify(mvs, wc=SHRUB, clum_code=None, elevation=None, arid=False):
    """One point's class."""
    return landcover.classify(np.array([mvs]), np.array([wc]),
                              None if elevation is None else np.array([elevation], dtype=float),
                              None if clum_code is None else np.array([clum_code]), arid=arid)[0]


# -- NVIS subgroups -> classes (Q2) --------------------------------------------------------------------------------

@pytest.mark.parametrize("numbers,key", [
    ((1, 2, 3, 4, 6, 8, 11, 12, 13, 14, 15, 16, 26, 28, 40, 47, 53, 54, 58, 60, 62, 74, 75), FOREST),
    ((5, 7, 9, 19, 48, 59, 70, 71, 79, 97), WOODLAND),
    ((34, 35, 36, 37, 64), TUSSOCK),
    ((38, 41, 44, 57, 63), WET),
    ((30, 49, 50, 80, 32, 21, 25), HEATH),
    ((33,), HUMMOCK),
    ((10, 18, 23, 27, 51, 52, 66, 72), HUMMOCK_W),
    ((31, 39, 93), CHENOPOD),
    ((22, 56, 65, 73), CHENOPOD_W),
    ((29, 55, 68, 69), SCRUB_RED),
    ((20, 24, 45, 61, 67), MULGA),
    ((90, 91, 92), ROUGH),
    ((17, 42), BARE),
    ((43,), SALT),
    ((98,), PASTURE),
])
def test_nvis_subgroups_take_the_classes_of_the_design(numbers, key):
    assert set(landcover.nvis_classes(np.array(numbers)).tolist()) == {key}


def test_every_subgroup_is_in_one_class_and_unknown_is_a_gap():
    numbers = [n for ns in landcover._NVIS.values() for n in ns]
    assert len(numbers) == len(set(numbers)) == 83  # every NVIS 7.0 subgroup (the raster's others: 0, 99)
    assert landcover.nvis_classes(np.array([99, 0, 255, 300])).tolist() == [grass.UNKNOWN] * 4
    # Every class but the mainland's own heath, and the arid forms the look makes, is one of Tasmania's or new.
    assert set(landcover._NVIS) - {landcover.WATER} <= set(grass.BY_KEY)


def test_the_twelve_mainland_classes_have_materials_textures_and_letters():
    new = (HUMMOCK, HUMMOCK_W, CHENOPOD, CHENOPOD_W, SCRUB_RED, MULGA, BARE_RED, SALT, PASTURE_DRY, CROP, HEATH,
           ALPINE)
    assert [grass.BY_KEY[k].letter for k in new] == list("HAQDUVEJLNOZ")
    for k in new:
        c = grass.BY_KEY[k]
        assert c.material.startswith("terrain_") and c.texture in textures.LIBRARY and c.material in grass.MESHES
        assert sum(s in f"1GRASS_T012{c.letter}" for s in package.SURFACE_KEYS + ("WALL",)) == 1
    # Tasmania's classes come first, in their order, so a Tasmanian track's materials don't move.
    assert [c.key for c in grass.CLASSES[:12]] == [grass.PASTURE, grass.SHORT, TUSSOCK, WOODLAND, grass.MOOR, WET,
                                                    grass.BRACKEN, ROUGH, FOREST, grass.CANOPY, BARE, grass.CUT]


def test_mainland_ground_textures_are_red_where_arid_and_keep_tasmanias_seeds():
    names = list(textures.GROUND_COVERS)
    assert names[:10] == ["ground_short", "ground_tussock", "ground_moor", "ground_wet", "ground_bracken",
                          "ground_rough", "ground_woodland", "ground_forest", "ground_canopy", "ground_bare"]
    for name in ("ground_hummock", "ground_chenopod", "ground_mulga", "ground_bare_red", "ground_scrub_red"):
        r, g, b = np.asarray(textures.LIBRARY[name](size=128)).reshape(-1, 3).mean(axis=0)
        assert r > g > b and r > 1.25 * b, name
    salt = np.asarray(textures.LIBRARY["ground_salt"](size=128)).reshape(-1, 3).mean(axis=0)
    assert salt.min() > 170  # a pale crust
    cut = np.asarray(textures.LIBRARY["ground_cut_red"](size=128)).reshape(-1, 3).mean(axis=0)
    clay = np.asarray(textures.LIBRARY["ground_cut"](size=128)).reshape(-1, 3).mean(axis=0)
    assert cut[0] - cut[2] > clay[0] - clay[2]  # redder than Tasmania's clay


# -- land use and WorldCover (Q5, Q6, Q7) ----------------------------------------------------------------------------

@pytest.mark.parametrize("code,use", [
    (113, landcover.USE_NATIVE), (221, landcover.USE_NATIVE), (210, landcover.USE_NATIVE),
    (311, landcover.USE_PLANTATION), (412, landcover.USE_PLANTATION),
    (331, landcover.USE_CROP), (338, landcover.USE_CROP), (432, landcover.USE_CROP),
    (325, landcover.USE_PASTURE), (423, landcover.USE_PASTURE), (343, landcover.USE_PASTURE),  # horticulture
    (365, landcover.USE_PASTURE), (520, landcover.USE_PASTURE), (542, landcover.USE_PASTURE),  # rural residential
    (563, landcover.USE_PASTURE), (540, landcover.USE_TOWN), (541, landcover.USE_TOWN),
    (572, ""), (575, ""), (553, ""), (555, ""), (610, ""), (clum.NO_DATA, ""), (0, ""),
])
def test_land_use_codes_say_what_the_ground_is_and_roads_and_resorts_say_nothing(code, use):
    assert landcover.land_use(np.array([code])).tolist() == [use]


def test_cleared_land_is_crop_pasture_or_town_by_its_land_use():
    assert _classify(98, GRASS_WC, 331) == CROP and _classify(98, CROP_WC, 436) == CROP
    assert _classify(98, GRASS_WC, 325) == PASTURE and _classify(98, TREE, 451) == PASTURE  # an orchard
    assert _classify(98, GRASS_WC, 541) == PASTURE  # lawns, as Tasmania's towns
    assert _classify(98, TREE, 541) == WOODLAND  # a leafy town: the Dandenong Ranges' villages
    assert _classify(98, TREE, 541, arid=True) == MULGA and _classify(98, GRASS_WC, 541, arid=True) == PASTURE_DRY
    # Regrowth and unknown cells take land use too; native vegetation keeps its class whatever CLUM says.
    assert _classify(91, GRASS_WC, 331) == CROP and _classify(99, GRASS_WC, 325) == PASTURE
    assert _classify(36, GRASS_WC, 325) == TUSSOCK and _classify(3, TREE, 331) == FOREST


def test_transport_and_recreation_leave_nvis_and_worldcover_to_decide():
    for code in (572, 553):
        assert _classify(3, TREE, code) == FOREST  # a road reserve through forest stays forest
        assert _classify(98, GRASS_WC, code) == PASTURE
        assert _classify(98, TREE, code) == WOODLAND  # trees along a road through cleared land don't stand on a lawn
        assert _classify(36, GRASS_WC, code) == TUSSOCK


def test_plantations_are_forest_and_cleared_cells_under_bush_too():
    assert _classify(36, TREE, 311) == FOREST and _classify(36, TREE, 311, arid=True) == SCRUB_RED
    # NVIS "cleared" in a national park where WorldCover sees trees: a road reserve generalised to 100 m.
    assert _classify(98, TREE, 113) == FOREST and _classify(98, GRASS_WC, 113) == PASTURE
    assert _classify(98, TREE, 113, arid=True) == SCRUB_RED


def test_worldcover_finds_paddocks_bare_ground_wetland_towns_and_water():
    assert _classify(3, GRASS_WC, 325) == PASTURE and _classify(3, CROP_WC, 331) == CROP  # a paddock in a forest cell
    # Grass in a national park's forest isn't a paddock but a clearing: no trees stand there, so no bare forest floor.
    assert _classify(3, GRASS_WC, 113) == WOODLAND and _classify(3, GRASS_WC, 113, arid=True) == MULGA
    assert _classify(3, SHRUB, 113) == FOREST and _classify(36, GRASS_WC, 113) == TUSSOCK
    assert _classify(36, TREE, 325) == TUSSOCK  # trees in an open class leave it alone
    assert _classify(36, BARE_WC) == BARE and _classify(36, BARE_WC, arid=True) == BARE_RED
    assert _classify(43, BARE_WC, arid=True) == SALT  # a salt pan stays salt
    assert _classify(3, WETLAND) == WET and _classify(98, BUILT) == PASTURE
    assert _classify(3, WATER_WC) == BARE and _classify(46, SHRUB) == BARE  # under the water mesh
    assert _classify(99, SHRUB) == PASTURE and _classify(99, SHRUB, arid=True) == PASTURE_DRY  # a gap


def test_a_salt_lake_s_crust_is_only_where_nothing_grows():
    """NVIS counts coastal lagoons with the salt lakes: at Tweed Heads the forest stood on what looked like snow."""
    assert _classify(43, TREE) == FOREST and _classify(43, TREE, arid=True) == SCRUB_RED
    assert _classify(43, GRASS_WC) == WET and _classify(43, SHRUB) == WET
    assert _classify(43, SHRUB, arid=True) == CHENOPOD and _classify(43, BARE_WC) == SALT


# -- the arid look (Q3) ------------------------------------------------------------------------------------------------

def test_a_track_is_arid_when_a_quarter_of_the_native_vegetation_round_it_is_arid_only():
    # 24 cells of spinifex among 100 native: temperate; 25: arid. Cleared land and gaps don't count.
    native = np.array([33] * 25 + [3] * 75 + [98] * 300 + [99] * 50)
    assert landcover.arid_share(native) == pytest.approx(0.25) and landcover.is_arid(0.25)
    assert not landcover.is_arid(landcover.arid_share(np.array([33] * 24 + [3] * 76 + [98] * 300)))
    assert landcover.arid_share(np.array([98, 99])) == 0.0
    # Every arid-only class counts; heath doesn't (it's coastal heath in the temperate look).
    assert landcover.arid_share(np.array([31, 22, 29, 20, 43, 10, 33])) == 1.0
    assert landcover.arid_share(np.array([30, 49, 50])) == 0.0


def test_in_the_arid_look_forest_woodland_heath_bare_and_pasture_take_red_ground():
    assert [_classify(n, SHRUB, arid=True) for n in (3, 5, 30, 17, 98)] == [SCRUB_RED, MULGA, MULGA, BARE_RED,
                                                                            PASTURE_DRY]
    assert [_classify(n, SHRUB) for n in (3, 5, 30, 17, 98)] == [FOREST, WOODLAND, HEATH, BARE, PASTURE]
    assert _classify(36, SHRUB, arid=True) == TUSSOCK and _classify(33, SHRUB, arid=True) == HUMMOCK  # unchanged


def test_the_region_is_sampled_within_25_km_of_the_road():
    line = np.column_stack([np.linspace(0, 10_000, 101), np.zeros(101)])
    pts = landcover.region_points(line)
    d = np.hypot(np.clip(pts[:, 0], 0, 10_000) - pts[:, 0], pts[:, 1])
    assert d.max() <= landcover.REGION_M and d.max() > landcover.REGION_M - 500
    assert np.isclose(len(pts) * 500 ** 2, 10_000 * 50_000 + np.pi * 25_000 ** 2, rtol=0.02)


# -- alpine (Q8) -------------------------------------------------------------------------------------------------------

def test_open_ground_from_1300_m_is_alpine():
    for mvs in (36, 38, 30, 17):  # tussock, wet tussock, heath, rock
        assert _classify(mvs, SHRUB, elevation=1300.0) == ALPINE
        assert _classify(mvs, SHRUB, elevation=1299.0) != ALPINE
    assert _classify(59, TREE, elevation=1700.0) == WOODLAND  # snow gum woodland stays woodland
    assert _classify(3, TREE, elevation=1700.0) == FOREST
    assert _classify(59, MOSS, elevation=1700.0) == ALPINE and _classify(59, MOSS, elevation=900.0) == WOODLAND
    assert _classify(36, SHRUB, elevation=np.nan) == TUSSOCK and _classify(36, SHRUB) == TUSSOCK  # no height: no rule


def test_cleared_ground_up_there_is_alpine_unless_it_s_farmed_or_a_town():
    assert _classify(98, GRASS_WC, elevation=1700.0) == ALPINE and _classify(98, GRASS_WC, elevation=1200.0) == PASTURE
    for code in (111, 553, 572):  # a national park, a resort, a road
        assert _classify(98, GRASS_WC, code, elevation=1700.0) == ALPINE
    for code in (325, 541):  # grazing (New England's tops), a village's lawns
        assert _classify(98, GRASS_WC, code, elevation=1350.0) == PASTURE
    assert _classify(98, TREE, 572, elevation=1700.0) == WOODLAND
    assert _classify(36, BUILT, elevation=1700.0) == ALPINE  # WorldCover's built-up cells along the road itself


# -- the cut batters' DEM gate (Q9) ------------------------------------------------------------------------------------

def test_cut_batters_only_where_the_dem_is_fine():
    from mapcreator.providers.ga.dem_5m import NationalElevation

    assert mesh_stage.cut_batters(SimpleNamespace(sample=None))  # Tasmania's 2 m DEM has no choice to make
    dem = NationalElevation.__new__(NationalElevation)
    dem.chosen = None
    assert not mesh_stage.cut_batters(dem)  # DEM-S
    dem.chosen = object()
    assert mesh_stage.cut_batters(dem)  # GA's 5 m or a state DEM
    # The arid look's cut is red rock, Tasmania's and the temperate look's clay.
    cut = grass.BY_KEY[grass.CUT]
    assert grass.ARID.texture(cut) == "ground_cut_red" and grass.TEMPERATE.texture(cut) == "ground_cut"
    assert grass.TASMANIA.texture(cut) == "ground_cut"


# -- the providers and the region (Q1; CLUM mirrored, missing CLUM) ----------------------------------------------------

@pytest.fixture
def mirrors(tmp_path, monkeypatch):
    """Small NVIS and CLUM rasters round an MGA55 point. NVIS: 3 km of cleared land (98) with 1 km of spinifex (33)
    to the east. CLUM: dryland cropping (331) west of the centre, transport (572) east of it. The climate is dry."""
    monkeypatch.setattr(dry_country, "is_dry", lambda lon, lat: True)
    centre = np.array([500_000.0, 5_200_000.0])
    ex, ny = Transformer.from_crs(28355, nvis.EPSG, always_xy=True).transform(*centre)
    cells = np.full((60, 60), 98, dtype=np.uint8)
    cells[:, 45:] = 33
    nv = tmp_path / "mvs.tif"
    with rasterio.open(nv, "w", driver="GTiff", width=60, height=60, count=1, dtype="uint8", crs=f"EPSG:{nvis.EPSG}",
                       transform=from_origin(ex - 3000, ny + 3000, 100, 100)) as dst:
        dst.write(cells, 1)
    cx, cy = Transformer.from_crs(28355, clum.EPSG, always_xy=True).transform(*centre)
    codes = np.full((80, 80), 331, dtype=np.uint16)
    codes[:, 40:] = 572
    cl = tmp_path / "clum.tif"
    with rasterio.open(cl, "w", driver="GTiff", width=80, height=80, count=1, dtype="uint16", crs=f"EPSG:{clum.EPSG}",
                       nodata=clum.NO_DATA, transform=from_origin(cx - 2000, cy + 2000, 50, 50)) as dst:
        dst.write(codes, 1)
    return nv, cl, centre


class _Cover:
    """WorldCover without the network: grassland everywhere."""

    def __init__(self, *a, **k):
        pass

    def load_corridor(self, *a, **k):
        pass

    def classes(self, x, y):
        return np.full(np.shape(x), GRASS_WC, dtype=np.int32)


@pytest.fixture
def no_network(monkeypatch):
    from mapcreator.providers.esa import worldcover

    monkeypatch.setattr(worldcover, "WorldCover", _Cover)


def test_clum_codes_come_from_the_cell_under_each_point(mirrors):
    _, path, centre = mirrors
    source = clum.Clum(str(path), 28355)
    source.load_corridor(centre[None], 1500.0)
    x = centre[0] + np.array([-1000.0, 1000.0, 90_000.0])
    assert source.codes(x, np.full(3, centre[1])).tolist() == [331, 572, clum.NO_DATA]


def _ground(settings, centre, caplog):
    line = np.column_stack([centre[0] + np.linspace(-1200, 1200, 25), np.full(25, centre[1])])
    with caplog.at_level(logging.WARNING):
        return regions._mainland_grass(28355)(line, 300.0, settings)


def test_the_mainland_ground_map_uses_nvis_clum_and_worldcover(mirrors, tmp_path, no_network, caplog):
    nv, cl, centre = mirrors
    gmap = _ground(SimpleNamespace(nvis_source=str(nv), clum_source=str(cl), cache_dir=tmp_path), centre, caplog)
    assert isinstance(gmap, landcover.RasterGroundMap) and len(gmap) == 1 and not gmap.notes
    xy = np.column_stack([centre[0] + np.array([-800.0, 800.0, 2000.0]), np.full(3, centre[1])])
    # Cropping to the west; to the east, transport says nothing, so NVIS's cleared land is pasture (dry: the only
    # native vegetation within 25 km is spinifex); then the spinifex.
    assert gmap.look is grass.ARID and gmap.arid_share == 1.0
    assert gmap.classes(xy).tolist() == [CROP, PASTURE_DRY, HUMMOCK]
    assert [a.dataset for a in gmap.attributions] == [nvis.ATTRIBUTION.dataset, clum.ATTRIBUTION.dataset,
                                                      "ESA WorldCover 10 m 2021 v200 (land cover)"]
    assert not caplog.records


def test_without_clum_the_classes_come_from_nvis_and_worldcover_with_a_warning(mirrors, tmp_path, no_network, caplog):
    nv, _, centre = mirrors
    xy = np.column_stack([centre[0] + np.array([-800.0, 800.0]), np.full(2, centre[1])])
    for clum_source, note in (("", "CLUM not configured"), (str(tmp_path / "missing.tif"), "CLUM unavailable")):
        caplog.clear()
        gmap = _ground(SimpleNamespace(nvis_source=str(nv), clum_source=clum_source, cache_dir=tmp_path), centre,
                       caplog)
        assert gmap.notes == (note,) and gmap.clum is None
        assert gmap.classes(xy).tolist() == [PASTURE_DRY, PASTURE_DRY]  # no crop without land use
        assert clum.ATTRIBUTION not in gmap.attributions
        assert any("NVIS and WorldCover only" in r.getMessage() for r in caplog.records)
    # Without the NVIS mirror there's no ground map at all: one terrain material, as before.
    assert _ground(SimpleNamespace(nvis_source="", clum_source="", cache_dir=tmp_path), centre, caplog) is None


def test_the_look_is_judged_on_the_region_not_the_corridor(mirrors, tmp_path, no_network, caplog):
    nv, cl, centre = mirrors
    # A road 1 km long in the west of the cleared land: its 300 m corridor holds no native vegetation at all, but
    # the spinifex 1.5-3 km east is all there is within 25 km, so the track is arid.
    line = np.column_stack([centre[0] + np.linspace(-2500, -1500, 11), np.full(11, centre[1])])
    settings = SimpleNamespace(nvis_source=str(nv), clum_source=str(cl), cache_dir=tmp_path)
    gmap = regions._mainland_grass(28355)(line, 300.0, settings)
    near = np.column_stack([centre[0] + np.linspace(-2700, -1300, 50), np.full(50, centre[1])])
    assert set(gmap.classes(near).tolist()) <= {CROP, PASTURE_DRY} and gmap.look is grass.ARID


def test_no_red_ground_where_the_climate_is_neither_dry_nor_tropical(mirrors, tmp_path, no_network, monkeypatch, caplog):
    # Round Budgewoi, on the coast north of Sydney, NVIS counts the lagoons among the salt lakes: a quarter of the native
    # vegetation, so its streets ran through a red desert.
    nv, cl, centre = mirrors
    settings = SimpleNamespace(nvis_source=str(nv), clum_source=str(cl), cache_dir=tmp_path)
    monkeypatch.setattr(dry_country, "is_dry", lambda lon, lat: False)
    gmap = _ground(settings, centre, caplog)
    assert gmap.look is grass.TEMPERATE and gmap.arid_share == 1.0 and dry_country.ATTRIBUTION in gmap.attributions
    xy = np.column_stack([centre[0] + np.array([-800.0, 800.0, 2000.0]), np.full(3, centre[1])])
    assert gmap.classes(xy).tolist() == [CROP, PASTURE, TUSSOCK]
    # The spinifex on the sandstone of the wet and dry tropics does stand on red ground.
    monkeypatch.setattr(regions, "_middle", lambda centre_xy, epsg: (126.0, -15.5))
    assert _ground(settings, centre, caplog).look is grass.ARID

    def one(mvs, **kw):
        return landcover.classify(np.array([mvs]), np.array([SHRUB]), **kw)[0]

    # Mallee, mulga and "eucalyptus woodlands with a hummock grass understorey" (farms near Edenhope, Victoria).
    assert [one(k, temperate=True) for k in (29, 61, 10)] == [FOREST, WOODLAND, WOODLAND]
    assert [one(k) for k in (29, 61, 10)] == [SCRUB_RED, MULGA, HUMMOCK_W]
    assert one(31, temperate=True) == CHENOPOD and one(43, temperate=True) == one(43)  # samphire and lagoons stay
    # Where the grass is straw as well (Kingscote), its paddocks are dry pasture.
    assert [one(k, temperate=True, dry=True) for k in (29, 10, 98)] == [FOREST, WOODLAND, PASTURE_DRY]


def test_the_dry_climates_are_the_inland_ones():
    assert all(dry_country.is_dry(*p) for p in ((141.47, -31.95), (121.47, -30.75), (144.25, -23.44)))
    # Budgewoi, Kingscote, Esperance and Adelaide, straw in summer or not.
    assert not any(dry_country.is_dry(*p) for p in ((151.56, -33.23), (137.64, -35.66), (121.89, -33.86), (138.60, -34.93)))


def test_the_ground_map_keeps_tasmanias_warp_and_canopy():
    gmap = landcover.RasterGroundMap(lambda x, y: np.full(len(x), 3), arid_share=0.0)
    xy = np.column_stack([np.zeros(2), np.zeros(2)])
    assert gmap.materials(xy, np.array([10.0, 600.0])).tolist() == ["terrain_forest", "terrain_canopy"]
    arid = landcover.RasterGroundMap(lambda x, y: np.full(len(x), 3), arid_share=0.9)
    assert arid.look is grass.ARID
    assert arid.materials(xy, np.array([10.0, 600.0])).tolist() == ["terrain_scrub_red"] * 2  # no green canopy


# -- the looks: atlases and Grass FX (Q4, Q11) -----------------------------------------------------------------------

@pytest.mark.parametrize("look", list(grassfx.LAYOUTS))
def test_each_looks_atlas_layout_fits_the_8_by_4_grid_without_overlap(look):
    layout = grassfx.LAYOUTS[look]
    taken = np.zeros((grassfx.ROWS, grassfx.COLUMNS), int)
    for p in layout.pieces:
        assert 1 <= p.col and p.col - 1 + p.w <= grassfx.COLUMNS and 0 <= p.row and p.row + p.h <= grassfx.ROWS
        taken[p.row:p.row + p.h, p.col - 1:p.col - 1 + p.w] += 1
    assert taken.max() == 1 and taken[0].tolist() == [1] * grassfx.COLUMNS
    # Every piece its look's groups use is in its atlas.
    used = {piece for group in grass.LOOKS[look].groups for piece, _, _ in group}
    assert used <= set(layout.pieces)
    assert all(p.name in grassfx.DRAW for p in layout.pieces)


def test_tasmanias_layout_is_todays():
    assert grassfx.LAYOUTS["tasmania"].pieces == grassfx.PIECES and grass.TASMANIA.groups == grass.GROUPS
    assert grass.TASMANIA.configurations == grass.CONFIGURATIONS and not grass.TASMANIA.configs


def test_a_tasmanian_track_with_more_heath_than_moorland_takes_tasmanias_heath_look():
    assert grass.tasmania_look({"terrain_heath": 0.2, "terrain_moor": 0.1}) is grass.TASMANIA_HEATH
    assert grass.tasmania_look({"terrain_heath": 0.1, "terrain_moor": 0.2}) is grass.TASMANIA
    assert grass.tasmania_look({"terrain_forest": 0.9}) is grass.TASMANIA  # no heath: as before
    heath = grass.TASMANIA_HEATH
    # Group 1 and C are the temperate look's heath; the rest Tasmania's, bracken in D included.
    assert heath.groups[1] == grass.TEMPERATE.groups[1]
    assert heath.configurations["C"] == grass.TEMPERATE.configurations["C"]
    assert [heath.groups[g] for g in (0, 2, 3)] == [grass.GROUPS[g] for g in (0, 2, 3)]
    assert {k: v for k, v in heath.configurations.items() if k != "C"} == {
        k: v for k, v in grass.CONFIGURATIONS.items() if k != "C"}
    assert not heath.configs and not heath.textures


@pytest.fixture(scope="module")
def atlases():
    return {look: np.asarray(grassfx.atlas(look=look)).astype(int) for look in grassfx.LAYOUTS}


def _cells(a, p):
    x, y, w, h = p.pixels()
    return a[y:y + h, x:x + w]


def test_the_mainland_atlases_share_tasmanias_kept_pieces_exactly(atlases):
    tas = atlases["tasmania"]
    for look in ("temperate", "arid", "tasmania_heath"):
        for p in grassfx.LAYOUTS[look].keeps:
            assert np.array_equal(_cells(atlases[look], p), _cells(tas, p)), (look, p.name)
        for p in grassfx.LAYOUTS[look].adds:
            cells = _cells(atlases[look], p)
            assert 0.05 < (cells[..., 3] > 0).mean() < 0.9, p.name  # something drawn, standing in its block
            assert (cells[-8:, :, 3] > 0).mean() > (cells[:8, :, 3] > 0).mean(), p.name  # on its bottom edge
            if p.colours == grassfx.SYNCED:
                assert (cells[..., 0] == 0).all() and (cells[..., 2] == 0).all(), p.name
            else:
                solid = cells[cells[..., 3] >= 128]
                assert ((solid[:, 0] > 0) | (solid[:, 2] > 0)).any(), p.name  # flowers or seed stalks


def test_the_temperate_atlas_draws_saltbush_where_bracken_was_and_keeps_its_heath(atlases, monkeypatch):
    layout = grassfx.LAYOUTS["temperate"]
    for p in (grassfx.BRACKEN, grassfx.BRACKEN_BROWN):
        assert p not in layout.pieces
    for p in (grassfx.SALTBUSH_TEMPERATE, grassfx.SALTBUSH_2, grassfx.BLUEBUSH):
        assert p in layout.adds and p.colours == grassfx.SYNCED
    # The heath is drawn first from the look's own generator, so it's exactly as it was before the saltbush.
    heath = (grassfx.HEATH, grassfx.HEATH_2, grassfx.HEATH_FLOWERING)
    assert layout.adds[:3] == heath
    monkeypatch.setitem(grassfx.LAYOUTS, "temperate", grassfx.Layout("temperate", layout.keeps, heath, 101))
    before = np.asarray(grassfx.atlas(look="temperate")).astype(int)
    for p in heath:
        assert np.array_equal(_cells(atlases["temperate"], p), _cells(before, p)), p.name
    # Three cells stay spare: the part-browned bracken's two and the last of row 3.
    owner = grassfx._cell_owner(layout.pieces)
    assert sorted(map(tuple, np.argwhere(owner == -1).tolist())) == [(2, 6), (2, 7), (3, 7)]


def test_tasmanias_heath_atlas_is_tasmanias_with_the_temperate_heath_in_buttongrass_cells(atlases):
    layout = grassfx.LAYOUTS["tasmania_heath"]
    assert layout.adds == (grassfx.HEATH, grassfx.HEATH_2, grassfx.HEATH_FLOWERING)
    assert set(layout.keeps) == set(grassfx.PIECES) - {grassfx.BUTTONGRASS, grassfx.BUTTONGRASS_2,
                                                       grassfx.BUTTONGRASS_FLOWERING}
    for p in layout.adds:  # the same shrubs as the mainland's
        assert np.array_equal(_cells(atlases["tasmania_heath"], p), _cells(atlases["temperate"], p)), p.name


def test_the_arid_atlas_leaves_out_what_no_group_uses(atlases):
    # The rushes' and bracken's cells are spare there: transparent, plain green.
    for p in (grassfx.RUSHES, grassfx.BRACKEN, grassfx.BRACKEN_BROWN):
        assert p not in grassfx.LAYOUTS["arid"].pieces
        cells = _cells(atlases["arid"], p)
        assert (cells[..., 3] == 0).all() and (cells[..., 0] == 0).all() and (cells[..., 2] == 0).all(), p.name


def test_the_atlases_are_dxt5_and_differ_by_look():
    dds = {look: grassfx.atlas_dds(look=look) for look in ("temperate", "arid")}
    for look, data in dds.items():
        assert data[:4] == b"DDS " and data[84:88] == b"DXT5" and len(data) > 2048 * 1024
    assert dds["temperate"] != dds["arid"]


def _ini(materials, look):
    ground = [c.material for c in grass.CLASSES if c.material in materials]
    return validate.ini_sections(package.ext_config_ini(
        grass_materials=[m for m in ["grass", *ground] if m in materials and grass.grows(m, look)],
        road_materials=["road"], version="t", bare_ground=[m for m in ground if not grass.grows(m, look)],
        grass_fx=grass.grass_fx(materials, look)))


def _maps(sections):
    out = {}
    for n, v in sections:
        if n.startswith("GRASS_FX_ADJUSTMENT_"):
            for m in v["MATERIALS"].split(", "):
                assert m not in out
                out[m] = v["MAP"]
    return out


def test_the_temperate_look_grows_heath_in_c_and_alpine_in_b():
    used = ["grass", "terrain", "terrain_tussock", "terrain_woodland", "terrain_wet", "terrain_rough",
            "terrain_forest", "terrain_heath", "terrain_alpine", "terrain_crop", "terrain_cut"]
    sections = _ini(used, grass.TEMPERATE)
    by = dict(sections)
    # Regrowth is sparse tussock (B at 0.6): D is saltbush in this look.
    assert _maps(sections) == {"grass": "A", "terrain_tussock": "B", "terrain_woodland": "B, 0.5",
                               "terrain_alpine": "B, 0.6", "terrain_heath": "C", "terrain_wet": "C",
                               "terrain_rough": "B, 0.6"}
    assert by["GRASS_FX_TEXTURE_GROUP_1"]["PIECE_0"] == grassfx.HEATH.key()
    assert by["GRASS_FX_CONFIGURATION_C"]["TEXTURE_GROUP_1_CHANCE"] == "1"
    assert {"terrain_crop", "terrain_forest", "terrain_cut"} <= set(by["RAIN_FX"]["ROUGH_MATERIALS"].split(", "))
    assert "terrain_crop" not in by["GRASS_FX"]["GRASS_MATERIALS"].split(", ")  # crop: a texture only (Q5)


SALTBUSH_D = {"SHAPE_SIZE": "2", "SHAPE_TIDY": "0.5", "MASK_MAIN_THRESHOLD": "0.1", "MASK_RED_THRESHOLD": "0.15",
              "MASK_MAX_LUMINANCE": "0.6", "TEXTURE_BASE_CHANCE": "0.2"}


def test_the_temperate_look_grows_saltbush_on_chenopod_ground():
    # The Riverina's and the saltmarsh EVCs' chenopod ground: saltbush and bluebush, not bracken.
    used = ["grass", "terrain_chenopod", "terrain_chenopod_w", "terrain_heath", "terrain_rough"]
    sections = _ini(used, grass.TEMPERATE)
    by = dict(sections)
    assert _maps(sections) == {"grass": "A", "terrain_chenopod": "D", "terrain_chenopod_w": "D, 0.5",
                               "terrain_heath": "C", "terrain_rough": "B, 0.6"}
    group = by["GRASS_FX_TEXTURE_GROUP_3"]
    assert [group[f"PIECE_{n}"] for n in range(3)] == [
        grassfx.SALTBUSH_TEMPERATE.key(), grassfx.SALTBUSH_2.key(), grassfx.BLUEBUSH.key()]
    assert not {k for k in group if k.startswith("PIECE_3")}
    # The same pieces, chances and sway as the arid look's saltbush group, the first mound in cells of its own.
    arid = dict(_ini(["terrain_chenopod"], grass.ARID))["GRASS_FX_TEXTURE_GROUP_2"]
    assert {k: v for k, v in group.items() if k != "PIECE_0"} == {k: v for k, v in arid.items() if k != "PIECE_0"}
    assert grassfx.SALTBUSH_TEMPERATE.w == grassfx.SALTBUSH.w and grassfx.SALTBUSH_TEMPERATE.h == grassfx.SALTBUSH.h
    assert grassfx.DRAW[grassfx.SALTBUSH_TEMPERATE.name] is grassfx.DRAW[grassfx.SALTBUSH.name]
    # D is the arid look's saltbush, from group 3; no bracken anywhere in the look.
    d = by["GRASS_FX_CONFIGURATION_D"]
    assert {k: d[k] for k in SALTBUSH_D} == SALTBUSH_D
    assert [d[f"TEXTURE_GROUP_{g}_CHANCE"] for g in range(4)] == ["0", "0", "0", "1"]
    pieces = {p for g in grass.TEMPERATE.groups for p, _, _ in g}
    assert not {grassfx.BRACKEN, grassfx.BRACKEN_BROWN} & pieces
    # Heath and wetland keep C, its heath and sedges, as before.
    c = by["GRASS_FX_CONFIGURATION_C"]
    assert (c["TEXTURE_GROUP_1_CHANCE"], c["TEXTURE_GROUP_2_CHANCE"], c["TEXTURE_GROUP_3_CHANCE"]) == ("1", "0.2", "0")


def test_tasmania_and_the_arid_look_keep_their_d():
    assert grass.TASMANIA.configurations["D"] == grass.CONFIGURATIONS["D"]  # bracken and rank grass
    assert grass.TASMANIA.groups[3] == ((grassfx.BRACKEN, None, 0.6), (grassfx.BRACKEN_BROWN, 0.5, 0.6))
    assert grass.ARID.configurations["D"] == {**SALTBUSH_D, **grass.NO_PIECES, "TEXTURE_GROUP_2_CHANCE": "1"}
    assert grass.ARID.groups[2] == ((grassfx.SALTBUSH, None, 0.2), (grassfx.SALTBUSH_2, None, 0.2),
                                    (grassfx.BLUEBUSH, 0.4, 0.2))
    assert grass.ARID.configs == {WET: ("", 1.0), ROUGH: ("", 1.0)}


def test_a_temperate_track_on_chenopod_ground_gets_saltbush_end_to_end(tmp_path):
    """Synthetic stage run: NVIS saltbush (31) and saltbush under trees (22) in a temperate region (arid share 0)
    give the chenopod materials, the track's ext_config.ini grows saltbush on them, and its atlas has the pieces."""
    from mapcreator.pipeline.workdir import WorkDir

    # Saltbush west of x = 500 m, saltbush under trees east of it; the points sit well clear of the edge's warp.
    gmap = landcover.RasterGroundMap(lambda x, y: np.where(np.asarray(x) < 500.0, 31, 22), arid_share=0.0)
    assert gmap.look is grass.TEMPERATE
    xy = np.column_stack([[0.0, 1000.0], [0.0, 0.0]])
    materials = gmap.materials(xy, np.array([10.0, 10.0])).tolist()
    assert materials == ["terrain_chenopod", "terrain_chenopod_w"]
    sections = _ini(["grass", *materials], gmap.look)
    by = dict(sections)
    assert _maps(sections) == {"grass": "A", "terrain_chenopod": "D", "terrain_chenopod_w": "D, 0.5"}
    assert by["GRASS_FX_CONFIGURATION_D"]["TEXTURE_GROUP_3_CHANCE"] == "1"
    assert by["GRASS_FX_TEXTURE_GROUP_3"]["PIECE_2"] == grassfx.BLUEBUSH.key()
    # The track stage writes the temperate atlas, the same size as before (DXT5, 2048 x 1024, 9 mips).
    (tmp_path / mesh_stage.STAGE).mkdir()
    (tmp_path / mesh_stage.STAGE / "grass.json").write_text(json.dumps({"look": "temperate"}), encoding="utf-8")
    work = WorkDir(tmp_path)
    ext = tmp_path / "extension"
    mb = track_stage._write_grass_atlas(None, ext, track_stage._grass_look(work))
    data = (ext / grassfx.FILE).read_bytes()
    assert data == grassfx.atlas_dds(look="temperate") and data[84:88] == b"DXT5"
    assert len(data) == len(grassfx.atlas_dds(look="arid")) and mb == pytest.approx(2.8, abs=0.05)


def test_the_arid_look_grows_spinifex_in_c_and_saltbush_in_d():
    used = ["grass", "terrain_pasture_dry", "terrain_tussock", "terrain_mulga", "terrain_hummock",
            "terrain_hummock_w", "terrain_chenopod", "terrain_chenopod_w", "terrain_scrub_red", "terrain_bare_red",
            "terrain_salt", "terrain_wet", "terrain_rough", "terrain_crop"]
    sections = _ini(used, grass.ARID)
    by = dict(sections)
    assert _maps(sections) == {"grass": "A", "terrain_tussock": "B", "terrain_mulga": "B, 0.4",
                               "terrain_hummock": "C", "terrain_hummock_w": "C, 0.5", "terrain_chenopod": "D",
                               "terrain_chenopod_w": "D, 0.5"}
    grows = by["GRASS_FX"]["GRASS_MATERIALS"].split(", ")
    # Dry pasture, wetland and regrowth take the base configuration (CSP's defaults); red ground and salt none.
    assert {"terrain_pasture_dry", "terrain_wet", "terrain_rough"} <= set(grows)
    assert not {"terrain_scrub_red", "terrain_bare_red", "terrain_salt", "terrain_crop"} & set(grows)
    assert [n for n, _ in sections if n.startswith("GRASS_FX_TEXTURE_GROUP_")] == [
        "GRASS_FX_TEXTURE_GROUP_0", "GRASS_FX_TEXTURE_GROUP_1", "GRASS_FX_TEXTURE_GROUP_2"]  # group 3 unused
    assert by["GRASS_FX_TEXTURE_GROUP_1"]["PIECE_0"] == grassfx.SPINIFEX.key()
    assert by["GRASS_FX_TEXTURE_GROUP_2"]["PIECE_2"] == grassfx.BLUEBUSH.key()
    for name in "ABCD":
        values = by[f"GRASS_FX_CONFIGURATION_{name}"]
        assert all(f"TEXTURE_GROUP_{g}_CHANCE" in values for g in range(4)), name
        assert values["TEXTURE_GROUP_3_CHANCE"] == "0"


def test_the_track_stage_takes_its_look_from_the_mesh_stage(tmp_path):
    from mapcreator.pipeline.workdir import WorkDir

    work = WorkDir(tmp_path)
    assert track_stage._grass_look(work) is grass.TASMANIA  # no grass.json: Tasmania's, as before
    (tmp_path / mesh_stage.STAGE).mkdir()
    for written, look in (({"source": "TASVEG"}, grass.TASMANIA), ({"look": "arid"}, grass.ARID),
                          ({"look": "temperate"}, grass.TEMPERATE),
                          ({"look": "tasmania_heath"}, grass.TASMANIA_HEATH)):
        (tmp_path / mesh_stage.STAGE / "grass.json").write_text(json.dumps(written), encoding="utf-8")
        assert track_stage._grass_look(work) is look


def test_clums_vineyards_and_orchards_come_as_paddocks_and_its_crops_do_not(tmp_path):
    from mapcreator import regions
    from mapcreator.core import farm_rows

    centre = (520000.0, 5265000.0)
    cx, cy = Transformer.from_crs(28355, clum.EPSG, always_xy=True).transform(*centre)
    codes = np.full((80, 80), 331, np.uint16)
    codes[30:36, 42:50] = 449  # 300 x 400 m of grapes, orchards beside, and one lone cell of olives
    codes[36:40, 42:50] = 341
    codes[50, 50] = 342
    path = tmp_path / "clum.tif"
    with rasterio.open(path, "w", driver="GTiff", width=80, height=80, count=1, dtype="uint16",
                       crs=f"EPSG:{clum.EPSG}", nodata=clum.NO_DATA,
                       transform=from_origin(cx - 2000, cy + 2000, 50, 50)) as dst:
        dst.write(codes, 1)
    line = np.array([[centre[0] - 500, centre[1]], [centre[0] + 500, centre[1]]])
    got = regions._mainland_farms(28355)(line, 310.0, SimpleNamespace(clum_source=str(path), osm_index=""))
    assert got.attributions == (clum.ATTRIBUTION,)
    area = {}
    for f in got.farms:
        area[f.kind] = area.get(f.kind, 0) + f.polygon.area
    assert set(area) <= {farm_rows.VINES, farm_rows.ORCHARD, farm_rows.OLIVES}
    assert 90_000 < area[farm_rows.VINES] < 125_000  # less what's beyond the cells loaded
    x0, y0, x1, y1 = next(f.polygon for f in got.farms if f.kind == farm_rows.VINES).bounds
    assert 20 < x0 - centre[0] < 160 and 170 < y0 - centre[1] < 230  # back in the region's own grid
    assert regions._mainland_farms(28355)(line, 310.0, SimpleNamespace(clum_source="", osm_index="")) is None


# -- dry country ----------------------------------------------------------------------------------------------------

def test_summers_grass_is_as_green_as_it_should_be_in_every_state():
    places = {
        grass.DRY: {"Merredin": (118.28, -31.48), "Longreach": (144.25, -23.44), "Bourke": (145.94, -30.09),
                    "Southern Cross": (119.33, -31.23), "Mildura": (142.15, -34.20), "Port Augusta": (137.77, -32.49)},
        grass.STRAW: {"Tanunda": (138.96, -34.52), "Perth": (115.86, -31.95), "Mundaring": (116.17, -31.95),
                      "Bendigo": (144.28, -36.76), "Warrnambool": (142.48, -38.38), "Wagga": (147.37, -35.12),
                      "Campbell Town": (147.49, -41.93)},
        grass.FADING: {"Canberra": (149.13, -35.28), "Goulburn": (149.72, -34.75), "Lorne": (143.98, -38.54),
                       "Hobart": (147.33, -42.88)},
        grass.GREEN: {"Innisfail": (146.03, -17.52), "Brisbane": (153.0, -27.5), "Mount Glorious": (152.77, -27.33),
                      "Sydney": (151.0, -33.8), "Armidale": (151.67, -30.51), "Black Spur": (145.62, -37.59),
                      "Queenstown": (145.55, -42.08), "Darwin": (130.9, -12.45), "off the map": (100.0, -30.0),
                      "north of it": (150.0, 10.0)}}
    assert (dry_country.GREEN, dry_country.FADING, dry_country.STRAW, dry_country.DRY) == (
        grass.GREEN, grass.FADING, grass.STRAW, grass.DRY)
    wrong = {k: dry_country.summer_grass(*p) for state, found in places.items() for k, p in found.items()
             if dry_country.summer_grass(*p) != state}
    assert wrong == {}


def test_a_roads_grass_is_the_middle_of_whats_along_it_and_a_race_tracks_is_watered():
    def along(*lonlat, race=False):
        x, y = Transformer.from_crs(4326, 28355, always_xy=True).transform(*np.array(lonlat, dtype=float).T)
        return regions._grass_dryness(np.c_[x, y], 28355, race)[0]

    bendigo, black_spur, mildura = (144.28, -36.76), (145.62, -37.59), (142.15, -34.20)
    assert along(bendigo, bendigo, black_spur) == grass.STRAW
    assert along(black_spur, black_spur, bendigo) == grass.GREEN
    assert along(bendigo, bendigo, race=True) == grass.GREEN and along(mildura, mildura, race=True) == grass.DRY


def test_straws_paddocks_are_dry_but_not_its_towns_and_bare_paddocks_are_soil():
    def one(mvs, wc, code=None, dry=True):
        return landcover.classify(np.array([mvs]), np.array([wc]), None, None if code is None else np.array([code]),
                                  dry=dry)[0]

    assert one(98, GRASS_WC) == one(98, GRASS_WC, 320) == one(98, BUILT) == PASTURE_DRY
    assert one(98, GRASS_WC, dry=False) == PASTURE
    assert one(98, GRASS_WC, 541) == one(98, BUILT, 541) == PASTURE  # a town's lawns are watered
    assert one(98, TREE, 541) == one(98, TREE, 541, dry=False) == WOODLAND
    assert one(5, SHRUB) == WOODLAND and one(33, SHRUB) == HUMMOCK  # the bush keeps its own classes
    assert one(98, BARE_WC) == PASTURE_DRY and one(98, BARE_WC, dry=False) == BARE and one(17, BARE_WC) == BARE
    assert one(98, BARE_WC, 330) == one(98, BARE_WC, 330, dry=False) == CROP  # ploughed, not rock
    # A bare paddock in a woodland cell is a paddock where the land use map says so.
    assert one(5, BARE_WC, 330) == one(5, BARE_WC, 330, dry=False) == CROP and one(5, BARE_WC, 320) == PASTURE_DRY
    assert one(5, BARE_WC, 113) == one(5, BARE_WC) == one(5, BARE_WC, 320, dry=False) == BARE


def test_a_mainland_tracks_grass_follows_its_summer_but_for_arid_and_savanna_country():
    def look(**kw):
        return landcover.RasterGroundMap(lambda x, y: np.full(len(x), 98), **kw)

    keys = {s: look(summer=s).look.key for s in (grass.GREEN, grass.FADING, grass.STRAW, grass.DRY)}
    assert list(keys.values()) == ["temperate", "temperate_fading", "temperate_straw", "temperate_dry"]
    assert look().look is grass.TEMPERATE and look(summer=grass.DRY).look is grass.TEMPERATE_DRY
    assert look(summer=grass.DRY, arid_share=0.5).look is grass.ARID
    assert look(summer=grass.STRAW, savanna_cover=0.4).look is grass.SAVANNA_LOOK
    kinds = [look(summer=s).classes(np.zeros((1, 2)))[0] for s in keys]
    assert kinds == [PASTURE, PASTURE, PASTURE_DRY, PASTURE_DRY]


def test_tasmanias_paddocks_dry_and_its_towns_stay_greener():
    paddock, town, bush = (shapely.box(x, 0, x + 10, 10) for x in (0, 20, 40))
    areas = [(paddock, PASTURE), (town, PASTURE), (bush, WOODLAND)]
    assert [k for _, k in grass.dried(areas, [town])] == [PASTURE_DRY, PASTURE, WOODLAND]
    assert grass.TOWN_CODES <= {code for code, kind in grass.TASVEG.items() if kind == PASTURE}
    heath, moor = {"terrain_heath": 0.3, "terrain_moor": 0.1}, {"terrain_moor": 0.2}
    for state, end in ((grass.GREEN, ""), (grass.FADING, "_fading"), (grass.STRAW, "_straw"), (grass.DRY, "_straw")):
        look = grass.cured(grass.TASMANIA, state)
        assert look.key == "tasmania" + end
        assert grass.tasmania_look(heath, look).key == "tasmania_heath" + end and grass.tasmania_look(moor, look) is look


def test_a_straw_look_has_a_greener_verge_where_the_road_is_mostly_in_town():
    straw, dry = grass.LOOKS["temperate_straw"], grass.TEMPERATE_DRY
    street, highway = [PASTURE] * 5 + [WOODLAND] * 4 + [PASTURE_DRY], [PASTURE] * 4 + [PASTURE_DRY] * 6
    for look in (straw, dry, grass.LOOKS["tasmania_heath_straw"]):
        town = grass.in_town(look, street)
        assert town.key == look.key + "_town" and town.verge == "verge_fading" and look.verge == "verge_savanna"
        assert town.textures == look.textures and town.configurations == look.configurations
        assert grass.in_town(look, highway) is look and grass.in_town(look, []) is look
        assert grass.in_town(look, [PASTURE] * 3 + [FOREST] * 7) is look  # a few houses in the bush
    for look in (grass.TEMPERATE, grass.LOOKS["temperate_fading"], grass.ARID, grass.SAVANNA_LOOK):
        assert grass.in_town(look, street) is look  # their pasture is any
    assert grass.tasmania_look({"terrain_heath": 1.0}, grass.in_town(grass.LOOKS["tasmania_straw"], street)).key == (
        "tasmania_heath_straw_town")


def test_the_ground_dries_by_steps_and_its_grass_takes_the_same_colours():
    """The verge's and the paddocks' colours go from green to straw, and the blades (which take the ground's colour, where
    the look's mask lets them grow) are told to accept it."""
    def green_red(name):  # the satellites' own measure, but on the texture's colours
        r, g, _ = textures.mean_colour(textures.LIBRARY[name]())
        return (g - r) / (g + r)

    verges = [green_red(grass.cured(grass.TEMPERATE, s).verge) for s in (grass.GREEN, grass.FADING, grass.STRAW)]
    paddocks = [green_red(n) for n in ("ground", "ground_fading", "ground_straw")]
    for steps in (verges, paddocks):
        assert steps[0] > steps[1] > steps[2] and steps[0] > 0 > steps[2] and steps[1] == pytest.approx(0, abs=0.04)
    pasture, dry = grass.BY_KEY[PASTURE], grass.BY_KEY[PASTURE_DRY]
    for key in ("tasmania", "tasmania_heath", "temperate"):
        fading, straw = grass.LOOKS[key + "_fading"], grass.LOOKS[key + "_straw"]
        assert fading.texture(pasture) == straw.texture(pasture) == "ground_fading"  # towns, where the paddocks are straw
        assert straw.texture(dry) == "ground_straw"
        for look, mask in ((fading, grass.CONFIGURATIONS["B"]), (straw, grass.SAVANNA_LOOK.configurations["B"])):
            base, sections = grass.grass_fx(["grass", "terrain", "terrain_pasture_dry"], look)
            configurations = dict(sections)
            for keys in (base, look.configurations["A"]):
                assert {k: keys[k] for k in ("MASK_MAIN_THRESHOLD", "MASK_RED_THRESHOLD")} == {
                    k: mask[k] for k in ("MASK_MAIN_THRESHOLD", "MASK_RED_THRESHOLD")}
            assert configurations  # the verge's
    for look in (grass.TASMANIA, grass.TASMANIA_HEATH, grass.TEMPERATE, grass.TEMPERATE_DRY):  # as they were
        assert not look.base


def test_every_look_draws_the_plants_of_one_of_the_five_atlases():
    assert {look.plants or look.key for look in grass.LOOKS.values()} == set(grassfx.LAYOUTS)
    for look in grass.LOOKS.values():
        assert look.groups == grass.LOOKS[look.plants or look.key].groups
        assert all(name in textures.LIBRARY for name in look.textures.values())


def test_dry_looks_loose_roads_are_cured_or_red_and_nothing_else_changes():
    assert grass.TEMPERATE.road("gravel_road") == "gravel_road" and grass.ARID.road("road_marked") == "road_marked"
    assert grass.ARID.road("gravel_road_narrow_fade") == "gravel_road_narrow_red_fade"
    assert grass.TEMPERATE_DRY.road("dirt_road_damp_ends") == "dirt_road_dry_damp_ends"
    for look in grass.LOOKS.values():
        assert look.verge in textures.LIBRARY
        for road in ("gravel_road", "gravel_road_narrow", "dirt_road", "dirt_road_narrow"):
            for end in ("", "_fade", "_damp", "_damp_ends"):
                assert look.road(road + end) in textures.LIBRARY
    def green(name):  # the share of a road's middle strip that is greener than it is red
        a = np.asarray(textures.LIBRARY[name]().convert("RGB"), float)[:, 245:267]
        return float((a[..., 1] > a[..., 0]).mean())
    assert green("gravel_road_narrow") > 0.3
    assert max(green("gravel_road_narrow_dry"), green("gravel_road_narrow_red")) < 0.02
    assert 0.05 < green("gravel_road_narrow_fading") < green("gravel_road_narrow")
    red, grey = (textures.mean_colour(textures.LIBRARY[n]()) for n in ("gravel_road_red", "gravel_road"))
    assert red[0] / red[2] > 1.6 > grey[0] / grey[2]


def test_dry_looks_throw_pale_dirt_of_their_own_earth():
    dry, red, wet = (textures.tyre_dirt_colours(look.road("gravel_road"), look.verge)
                     for look in (grass.TEMPERATE_DRY, grass.ARID, grass.TEMPERATE))
    assert dry["SOIL_COLOR_A"] == "#966848" and red["SOIL_COLOR_A"] == "#BE6C3E"
    assert wet == textures.tyre_dirt_colours()  # elsewhere nothing changes
    light = lambda c: sum(int(c[i:i + 2], 16) for i in (1, 3, 5))  # noqa: E731
    assert light(dry["DIRT_COLOR_B"]) > 0.75 * light(dry["DIRT_COLOR_A"]) > light(wet["DIRT_COLOR_B"])


def test_a_european_road_mostly_over_moor_has_a_tawny_verge():
    from mapcreator.core import grass

    beside = [grass.HEATH, grass.TUSSOCK, grass.MOOR, grass.PASTURE, grass.PASTURE]
    moor = grass.on_moor(grass.EUROPE, beside)
    assert moor.verge == "verge_moor" and moor.texture(grass.BY_KEY[grass.PASTURE]) == grass.EUROPE.texture(
        grass.BY_KEY[grass.PASTURE])  # its fields stay green
    assert grass.on_moor(grass.EUROPE, beside[2:]) is grass.EUROPE
    assert grass.on_moor(grass.TASMANIA, beside) is grass.TASMANIA and grass.on_moor(grass.ALPS, beside) is grass.ALPS
