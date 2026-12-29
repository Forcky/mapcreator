"""The tropical north's look (`core.savanna`): which roads take it, its ground, its grass and its trees."""

from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
import shapely
from pyproj import Transformer
from rasterio.transform import from_origin

from mapcreator import regions
from mapcreator.core import grass, landcover, savanna, scenery, species, textures, treefx
from mapcreator.providers.dcceew import nvis

TOP_END = -13.0


def _region(**cells):
    return np.concatenate([np.full(n, int(k[1:])) for k, n in cells.items()])


@pytest.mark.parametrize("codes, lat, cover", [
    (_region(_7=100), TOP_END, 0.40),
    (_region(_7=60, _98=500), TOP_END, 0.40),  # cleared land isn't native vegetation
    (_region(_7=60, _10=40), TOP_END, 0.40),  # sandstone country with spinifex: arid before
    (_region(_9=50, _48=50), -18.0, 0.225),  # north Queensland's woodland and open woodland
    (_region(_7=40, _33=60), -17.0, None),  # mostly spinifex: stays arid
    (_region(_9=40, _2=60), -17.0, None),  # the rainforest coast: stays temperate
    (_region(_9=100), -23.0, None),  # the same woodland further south
    (_region(_98=100), TOP_END, None),
])
def test_a_road_is_in_savanna_country_by_its_region_and_latitude(codes, lat, cover):
    assert landcover.savanna_cover(codes, lat) == (None if cover is None else pytest.approx(cover))


# The mix of NVIS cells within 25 km of seven places, as percentages, read off the published map.
@pytest.mark.parametrize("cells, lat, is_savanna", [
    ({4: 2, 5: 10, 7: 31, 8: 9, 9: 28, 11: 5, 15: 4, 48: 1, 98: 6}, -13.1, True),  # Litchfield
    ({7: 39, 9: 4, 10: 34, 34: 13, 98: 10}, -15.77, True),  # Kununurra: spinifex ranges, savanna the larger part
    ({7: 2, 8: 24, 21: 1, 41: 14, 42: 1, 98: 2, 99: 55}, -17.96, True),  # Broome, half of it sea
    ({9: 7, 15: 2, 16: 12, 19: 75, 24: 1}, -18.29, True),  # Georgetown
    ({8: 7, 9: 6, 11: 7, 18: 54, 19: 6, 48: 17}, -15.6, False),  # Victoria River: low gums over spinifex
    ({2: 20, 5: 6, 6: 6, 7: 2, 9: 8, 15: 1, 16: 2, 46: 2, 98: 19, 99: 30}, -16.92, False),  # Cairns: rainforest
    ({33: 57, 34: 3, 37: 39}, -18.22, False),  # Halls Creek: spinifex and Mitchell grass
])
def test_the_rule_on_real_places(cells, lat, is_savanna):
    codes = np.repeat(list(cells), list(cells.values()))
    assert (landcover.savanna_cover(codes, lat) is not None) == is_savanna


def _classify(mvs, wc=landcover.WC_TREE, clum=None, state=None):
    return landcover.classify(np.array([mvs]), np.array([wc]), None, None if clum is None else np.array([clum]),
                              tropical=True, state=None if state is None else np.array([state], dtype=object))[0]


def test_the_savanna_looks_ground():
    assert [_classify(n) for n in (7, 9, 48, 8, 11, 15)] == [grass.SAVANNA] * 6
    assert [_classify(n) for n in (2, 40, 62)] == [grass.FOREST] * 3  # rainforest, mangrove, vine thicket
    assert _classify(33) == grass.HUMMOCK and _classify(35) == grass.TUSSOCK
    assert _classify(98, landcover.WC_GRASS, 210) == grass.PASTURE_DRY
    assert _classify(98, landcover.WC_TREE, 113) == grass.SAVANNA  # a road reserve through a national park
    assert _classify(98, landcover.WC_TREE, 541) == grass.SAVANNA  # a leafy town
    assert _classify(7, landcover.WC_GRASS, 325) == grass.PASTURE_DRY  # a paddock
    # A state map's word wins over NVIS's: its rainforest in a savanna cell, its grassy woodland in a rainforest one.
    assert _classify(15, state=grass.FOREST) == grass.FOREST and _classify(2, state=grass.WOODLAND) == grass.SAVANNA


def test_the_look_draws_dry_grass_and_no_other_look_changes():
    gmap = landcover.RasterGroundMap(lambda x, y: np.full(len(x), 7), savanna_cover=0.4, arid_share=0.3)
    assert gmap.look is grass.SAVANNA_LOOK  # ahead of the arid test
    xy = np.zeros((2, 2))
    assert gmap.materials(xy, np.array([10.0, 600.0])).tolist() == ["terrain_savanna"] * 2  # no green canopy far off
    assert {k: v.verge for k, v in grass.LOOKS.items()} == {
        **{k + end: verge for k in ("tasmania", "tasmania_heath", "temperate")
           for end, verge in (("", "grass"), ("_fading", "verge_fading"), ("_straw", "verge_savanna"),
                               ("_straw_town", "verge_fading"))},
        "temperate_dry": "verge_savanna", "temperate_dry_town": "verge_fading", "arid": "verge_arid",
        "savanna": "verge_savanna", "europe": "grass", "europe_moor": "verge_moor", "alps": "grass",
        "mediterranean": "verge_savanna",
        "rockies": "verge_fading", "red_rock": "verge_savanna"}
    for name in ("ground_savanna", "verge_savanna"):
        r, g, b = textures.mean_colour(textures.LIBRARY[name]())
        assert r > g > b  # straw, not green
    keys, sections = grass.grass_fx(["grass", "terrain_savanna", "terrain_wet"], grass.SAVANNA_LOOK)
    maps = {v["MATERIALS"]: v["MAP"] for n, v in sections if n.startswith("GRASS_FX_ADJUSTMENT")}
    assert maps == {"grass": "A", "terrain_savanna": "B", "terrain_wet": "D"}


class _Map:
    """A vegetation map with one code and family everywhere."""

    attributions = ("credit",)

    def __init__(self, code, family):
        self.code, self.family = code, family

    def __len__(self):
        return 1

    def at(self, xy):
        return np.zeros(len(xy), dtype=np.int64)

    def codes(self, where):
        return np.full(len(where), self.code, dtype=object)

    def families(self, xy, height, where=None):
        return np.full(len(xy), self.family, dtype=object)

    def keep_made_up(self, xy, corridor, rng, *, mask_agreed):
        return np.ones(len(xy), dtype=bool)


LINE = np.column_stack([np.linspace(0, 1000, 101), np.zeros(101)])


def _candidates(reach=350.0):
    rng = np.random.default_rng(1)
    region = shapely.LineString(LINE).buffer(reach, cap_style="flat").difference(shapely.LineString(LINE).buffer(6))
    xy = scenery.candidates_from_cover(region, rng)
    return scenery.keep_trees(scenery.Trees(xy, np.full(len(xy), 18.0)), LINE, 1000.0, rng, real_crowns=False,
                              per_km=1e9).xy


def _families(code, family):
    xy = _candidates()
    return species.counts(savanna.SavannaMap(_Map(code, family), LINE, 0.4).families(xy, np.zeros(len(xy))))


def test_eucalypts_become_a_canopy_and_a_lower_layer():
    n = len(_candidates())
    got = _families("MVS07", species.DRY_SMOOTH)
    assert set(got) == {species.SAVANNA_LOW, species.SAVANNA_ROUGH, species.SAVANNA_SMOOTH}
    assert got[species.SAVANNA_LOW] / n == pytest.approx(0.5, abs=0.03)
    assert got[species.SAVANNA_ROUGH] / (n - got[species.SAVANNA_LOW]) == pytest.approx(0.75, abs=0.03)
    # Queensland's REs name their own bark; low woodland has no taller layer; other trees stay what they were.
    assert set(_families("RE9.5.1", species.DRY_SMOOTH)) == {species.SAVANNA_LOW, species.SAVANNA_SMOOTH}
    assert set(_families("MVS19", species.DRY_SMOOTH)) == {species.SAVANNA_LOW}
    assert set(_families("MVS02", species.RAINFOREST)) == {species.RAINFOREST}


@pytest.mark.parametrize("cover", [0.15, 0.4])
def test_made_up_trees_are_thinned_to_the_published_cover(cover):
    xy = _candidates()
    m = savanna.SavannaMap(_Map("MVS07", species.DRY_SMOOTH), LINE, cover)
    keep = m.keep_made_up(xy, None, np.random.default_rng(2), mask_agreed=True)
    near = (np.abs(xy[:, 1]) < 60) & (np.abs(xy[:, 0] - 500) < 300)
    per_ha = keep[near].sum() / (600 * 108 / 10_000)
    # A little over: the road's own gap makes the trees beside it look sparser than they are.
    assert per_ha == pytest.approx(savanna.trees_per_ha(cover), rel=0.2)
    # Further out the bands have thinned the trees already, and they're thinned by the same share again.
    far = (np.abs(xy[:, 1]) > 160) & (np.abs(xy[:, 1]) < 200) & (np.abs(xy[:, 0] - 500) < 300)
    assert keep[far].mean() == pytest.approx(keep[near].mean(), abs=0.1)
    # A thicket keeps every tree, and trees already sparser than the cover stay.
    dense = savanna.SavannaMap(_Map("MVS02", species.RAINFOREST), LINE, cover)
    assert dense.keep_made_up(xy, None, np.random.default_rng(2), mask_agreed=True).all()
    few = np.column_stack([np.arange(0, 1000, 60.0), np.full(17, 30.0)])
    assert m.keep_made_up(few, None, np.random.default_rng(2), mask_agreed=True).all()


def test_the_map_passes_everything_else_through():
    m = savanna.SavannaMap(_Map("MVS07", species.DRY_SMOOTH), LINE, 0.4)
    assert len(m) == 1 and m.attributions == ("credit",) and m.code == "MVS07"
    assert m.keep_made_up(np.zeros((0, 2)), None, np.random.default_rng(0), mask_agreed=True).shape == (0,)


def test_a_drawn_trees_crown_is_the_size_the_spacing_assumes():
    rng = np.random.default_rng(3)
    n = 4000
    fams = np.where(rng.random(n) < savanna.LOW_SHARE, species.SAVANNA_LOW, species.SAVANNA_ROUGH).astype(object)
    height = species.made_up_heights(fams, rng)
    names = list(treefx.MODEL_NAMES)
    model = treefx.assign_families(height, fams, names, rng)
    area = 0.0
    for i in np.unique(model):
        m = treefx.model(names[i])
        crown = shapely.MultiPoint(m.lods[0]["leaves"].pos[:, [0, 2]]).convex_hull.area
        area += crown * float(((height[model == i] / m.box[0]) ** 2).sum())
    assert area / n == pytest.approx(savanna.CROWN_M2, rel=0.1)


def test_the_region_wraps_the_vegetation_map_only_up_north(tmp_path, monkeypatch):
    def mirror(epsg, y):
        ex, ny = Transformer.from_crs(epsg, nvis.EPSG, always_xy=True).transform(500_000.0, y)
        path = tmp_path / f"mvs_{y:.0f}.tif"
        with rasterio.open(path, "w", driver="GTiff", width=60, height=60, count=1, dtype="uint8",
                           crs=f"EPSG:{nvis.EPSG}", transform=from_origin(ex - 3000, ny + 3000, 100, 100)) as dst:
            dst.write(np.full((60, 60), 9, dtype=np.uint8), 1)
        return SimpleNamespace(nvis_source=str(path), svtm_source="", qld_re_source="")

    for y, savannas in ((8_500_000.0, True), (6_500_000.0, False)):  # about 13.6 and 31.6 degrees south
        settings = mirror(28353, y)
        line = np.column_stack([500_000.0 + np.linspace(-500, 500, 11), np.full(11, y)])
        vmap = regions._mainland_vegetation(28353)(line, 300.0, settings)
        assert isinstance(vmap, savanna.SavannaMap) is savannas
        assert vmap.attributions == (nvis.ATTRIBUTION,)
