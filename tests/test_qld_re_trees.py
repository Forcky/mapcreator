"""Queensland's Regional Ecosystems type trees (`core.species.QldReMap`): each RE's description names its canopy, and
the species named give the families; the RE map hands over to NVIS outside Queensland, and the SVTM to it at the NSW
border. One read of the RE grid a build serves both the ground classes and the trees."""

import csv
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin

from mapcreator import regions
from mapcreator.core import landcover, reach, species, treefx
from mapcreator.core.species import (BANKSIA, CONIFER, DRY_ROUGH, DRY_SMOOTH, MALLEE, RAINFOREST, SHE_OAK, TEA_TREE,
                                     WATTLE, WET)
from mapcreator.providers import corridor_memo
from mapcreator.providers.base import Attribution
from mapcreator.providers.dcceew import nvis
from mapcreator.providers.esa import worldcover
from mapcreator.providers.nsw import svtm
from mapcreator.providers.qld import regional_ecosystems as qre
from mapcreator.providers.qld.regional_ecosystems import RegionalEcosystem
from mapcreator.providers.vic import evc

MGA56 = 28356
TREES_M = reach.SCENERY_M + 10  # the scenery stage's reach for the vegetation map


# -- Names to families ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bvg,description,families", [
    # The examples: a genus, or for the eucalypts a species, gives the family.
    ("16c", "Eucalyptus tereticornis woodland on Quaternary alluvium", (DRY_SMOOTH,)),
    ("10b", "Corymbia citriodora subsp. variegata open forest on Cainozoic igneous rocks especially trachyte",
     (DRY_SMOOTH,)),
    ("13c", "Eucalyptus crebra woodland on sedimentary rocks", (DRY_ROUGH,)),
    ("8a", "Lophostemon confertus open forest on Cainozoic igneous rocks", (WET,)),
    ("25a", "Acacia harpophylla shrubland on fine-grained sedimentary rocks", (WATTLE,)),
    ("22a", "Melaleuca quinquenervia open forest on sand plains", (TEA_TREE,)),
    ("20a", "Callitris glaucophylla woodland on sand plains", (CONIFER,)),
    ("25a", "Casuarina cristata open forest on clay plains", (SHE_OAK,)),
    ("29a", "Banksia aemula low open woodland on dunes", (BANKSIA,)),
    ("7a", "Semi-evergreen vine thicket with Brachychiton rupestris on sedimentary rocks", (RAINFOREST,)),
    ("2a", "Complex notophyll vine forest with Araucaria spp. on Cainozoic igneous rocks", (RAINFOREST,)),
    ("35a", "Mangrove closed forest to open shrubland of marine clay plains and estuaries", (TEA_TREE,)),
    # Ironbarks, boxes and bloodwoods are rough; gums and spotted gums smooth; brush box and flooded gum wet.
    ("13c", "Eucalyptus melanophloia, E. sideroxylon, E. fibrosa, E. drepanophylla, E. siderophloia woodland",
     (DRY_ROUGH,) * 5),
    ("13d", "Eucalyptus moluccana, E. populnea, E. microcarpa woodland", (DRY_ROUGH,) * 3),
    ("9c", "Corymbia intermedia, C. clarksoniana, C. erythrophloia open forest", (DRY_ROUGH,) * 3),
    ("16a", "Eucalyptus camaldulensis, Corymbia maculata, C. tessellaris woodland", (DRY_SMOOTH,) * 3),
    ("12b", "Eucalyptus grandis, E. pilularis open forest", (WET, WET)),
    # The swamp boxes are small trees of wet ground; Angophora's apples go by bark; Blakella reads as Corymbia.
    ("22a", "Lophostemon suaveolens open forest", (TEA_TREE,)),
    ("9h", "Angophora leiocarpa, A. floribunda woodland", (DRY_SMOOTH, DRY_ROUGH)),
    ("9e", "Blakella tessellaris, B. peltata woodland", (DRY_SMOOTH, DRY_ROUGH)),
    # Every species named before the formation counts once; "C intermedia" without its full stop is a Corymbia.
    ("13c", "Eucalyptus crebra +/- E. tereticornis, Corymbia tessellaris, Angophora spp. and E. melanophloia woodland "
            "on sedimentary rocks", (DRY_ROUGH, DRY_SMOOTH, DRY_SMOOTH, DRY_SMOOTH, DRY_ROUGH)),
    ("11a", "Mixed woodland with combinations of Eucalyptus crebra, E. melanophloia, E. tereticornis, Corymbia "
            "tessellaris, C intermedia woodland on Cainozoic igneous rocks",
     (DRY_ROUGH, DRY_ROUGH, DRY_SMOOTH, DRY_SMOOTH, DRY_ROUGH)),
    ("12a", "Eucalyptus crebra +/- Callitris glaucophylla +/- Allocasuarina luehmannii +/- Acacia spp. woodland",
     (DRY_ROUGH, CONIFER, SHE_OAK, WATTLE)),
    # Led by its formation, the names after it up to the understorey; with dominants named, nothing after them.
    ("9g", "Open forest with Eucalyptus acmenoides or E. helidonica on Cainozoic igneous rocks", (DRY_ROUGH,) * 2),
    ("9g", "Open forest with Eucalyptus acmenoides and a shrub layer of Acacia spp.", (DRY_ROUGH,)),
    ("13c", "Eucalyptus crebra woodland with patches of semi-evergreen vine thicket on igneous rocks", (DRY_ROUGH,)),
    ("23a", "Acacia aneura dominates the very sparse tree layer", (WATTLE,)),
    # Only the first sentence: the next are the understorey. A note that it's now mapped elsewhere is skipped.
    ("13d", "Eucalyptus moluccana open forest +/- E. tereticornis. Understorey of Acacia spp. and Melaleuca spp.",
     (DRY_ROUGH, DRY_SMOOTH)),
    ("21a", "This vegetation community is now mapped as 2.3.65. Melaleuca viridiflora low open woodland.",
     (TEA_TREE,)),
    # Mallee makes its eucalypts mallee; in wet tall open forest a named eucalypt is wet forest.
    ("19b", "Eucalyptus leucophylla open mallee shrubland with a ground layer of Triodia pungens", (MALLEE, MALLEE)),
    ("8a", "Eucalyptus tereticornis, Corymbia intermedia tall open forest", (WET, WET)),
    # A eucalypt we don't know takes its group's eucalypt family, a paddock gum in a group that isn't eucalypts.
    ("9d", "Eucalyptus reducta open forest to woodland", (DRY_ROUGH,)),
    ("10b", "Eucalyptus reducta open forest to woodland", (DRY_SMOOTH,)),
    ("25a", "Acacia harpophylla +/- Eucalyptus spp. open forest", (WATTLE, DRY_SMOOTH)),
    # Naming no tree we know: the group's family (heath is tea-tree, as the SVTM's heathlands), unless it leads with
    # open country.
    ("29b", "Heath and rock pavement with scattered shrubs or open woodland on Cainozoic igneous hills and mountains",
     (TEA_TREE,)),
    ("9e", "Erythrophleum chlorostachys woodland on sand", (DRY_ROUGH,)),
    ("19a", "Triodia pungens hummock grassland (north)", ()),
    ("34c", "Swamps with Cyperus spp., Schoenoplectus spp. and Eleocharis spp.", ()),
    ("30b", "Astrebla spp. tussock grassland on Cainozoic clay plains", ()),
    ("7a", "Closed sedgeland with emergent shrubs of Melaleuca quinquenervia", ()),
    ("16d", "River beds, open water or sand", ()),
])
def test_an_res_description_gives_its_trees_families(bvg, description, families):
    assert species.qld_re_families(RegionalEcosystem("12.8.1", bvg, description, "", "")) == families


@pytest.mark.parametrize("re1", ["non-remnant", "plantation", "water", "ocean", "estuary", "sand", ""])
def test_non_remnant_land_plantations_and_water_have_no_trees_of_their_own(re1):
    assert species.qld_re_families(RegionalEcosystem(re1, re1, "", "", "")) == ()


# The broad vegetation groups (BVG 1M) in the State's lookup table (MapServer table 34, version 13.1).
BVGS = ("1a 1b 2a 2b 2c 2d 3a 4a 4b 5a 5b 5c 5d 6a 6b 7a 7b 8a 8b 8c 8d 9a 9b 9c 9d 9e 9f 9g 9h 10a 10b 11a 11b 11c "
        "12a 12b 13a 13b 13c 13d 14a 14b 14c 14d 15a 15b 16a 16b 16c 16d 17a 17b 17c 18a 18b 18c 18d 19a 19b 19c "
        "19d 20a 21a 21b 22a 22b 22c 23a 23b 24a 24b 25a 26a 27a 27b 27c 28a 28b 28c 28d 28e 29a 29b 30a 30b 31a 31b "
        "32a 32b 33a 33b 34a 34b 34c 34d 34e 34f 34g 35a 35b").split()
UNTYPED_BVGS = {"16d", "24b", "28d", "35b"} | {b for b in BVGS if b[:2] in ("30", "31", "32", "33", "34")}


def test_every_group_is_typed_or_untyped_on_purpose_and_every_family_has_models():
    typed = {b for b in BVGS if species.qld_bvg_family(b)}
    assert typed == set(BVGS) - UNTYPED_BVGS
    assert species.qld_bvg_family("99z") is None and species.qld_bvg_family("non-remnant") is None
    families = set(species.QLD_GENERA) | set(species.QLD_EUCALYPTS) | set(species.QLD_BVG_FAMILY.values())
    families |= {f for f, _ in species._QLD_WORDS} | {f for f in species._QLD_EUCALYPT_GENERA.values() if f}
    assert families <= set(treefx.FAMILY_BANDS)
    # No species or genus is in two families.
    epithets = [e for names in species.QLD_EUCALYPTS.values() for e in names.split()]
    genera = [g for names in species.QLD_GENERA.values() for g in names.split()]
    assert len(epithets) == len(set(epithets)) and len(genera) == len(set(genera))
    assert not set(genera) & set(species._QLD_EUCALYPT_GENERA)


# -- The map: nearest RE, equal shares, NVIS outside ------------------------------------------------------------------

GAP = (152.3954, -28.0601)  # Cunninghams Gap
FRINGE, BRUSH_BOX, CLEARED, WATER = 5, 26, 31, 33
TABLE = [  # id, re1, dbvg1m, description, structure, wetland (the mirror's numbering for a window over the Gap)
    (FRINGE, "12.3.7", "16a", "Eucalyptus tereticornis, Casuarina cunninghamiana subsp. cunninghamiana +/- Melaleuca "
     "spp. fringing woodland", "Woodland", "Riverine"),
    (BRUSH_BOX, "12.8.9", "8a", "Lophostemon confertus open forest on Cainozoic igneous rocks", "Open Forest",
     "Not a Wetland"),
    (CLEARED, "non-remnant", "non-remnant", "", "", ""),
    (WATER, "water", "water", "", "", ""),
]


def _re_mirror(folder, centre, cells, cell=10):
    """An RE grid (EPSG:3577) of `cells` centred on `centre` (MGA56), with TABLE as its table."""
    ex, ny = Transformer.from_crs(MGA56, qre.EPSG, always_xy=True).transform(*centre)
    h, w = cells.shape
    path = folder / "qld_re.tif"
    with rasterio.open(path, "w", driver="GTiff", width=w, height=h, count=1, dtype="uint16", crs=f"EPSG:{qre.EPSG}",
                       nodata=qre.NO_DATA, transform=from_origin(ex - w * cell / 2, ny + h * cell / 2, cell, cell),
                       tiled=True, blockxsize=128, blockysize=128) as dst:
        dst.write(cells.astype(np.uint16), 1)
    with open(folder / "qld_re.csv", "w", encoding="utf-8", newline="") as f:
        out = csv.writer(f)
        out.writerow(["id", "re1", "dbvg1m", "description", "structure", "wetland", "bvg_description"])
        out.writerows([*row, ""] for row in TABLE)
    return path


@pytest.fixture
def gap(tmp_path):
    """A 2 km square of REs round Cunninghams Gap (10 m): from west to east 400 m of fringing woodland, 1.2 km of
    non-remnant land with a dam in it, 400 m of brush box; the top 200 m is outside Queensland."""
    centre = np.array(Transformer.from_crs(7844, MGA56, always_xy=True).transform(*GAP))
    cells = np.full((200, 200), CLEARED)
    cells[:, :40] = FRINGE
    cells[:, 160:] = BRUSH_BOX
    cells[90:110, 95:105] = WATER
    cells[:20] = qre.NO_DATA
    return _re_mirror(tmp_path, centre, cells), centre


def _xy(centre, *dxy):
    return centre + np.array(dxy, dtype=float).reshape(-1, 2)


class _Nvis:
    """Just enough of an `NvisMap` for the parts outside Queensland."""
    attributions = (Attribution("NVIS", "DCCEEW", "CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/"),)

    def __len__(self):
        return 2

    def at(self, xy):
        return np.full(len(xy), 58)

    def codes(self, where):
        return np.array([f"MVS{int(n):02d}" for n in where], dtype=object)

    def families(self, xy, height, where=None):
        return np.full(len(xy), WATTLE, dtype=object)


def test_cleared_land_takes_its_nearest_re_and_outside_queensland_nvis(gap):
    path, centre = gap
    res = qre.RegionalEcosystems(str(path), MGA56)
    res.load_corridor(_xy(centre, (-950, -100), (950, -100), (950, 950)), 100.0, halo_m=species.QLD_RE_NEAREST_M)
    vmap = species.QldReMap(res, _Nvis(), attributions=(qre.ATTRIBUTION,))
    assert vmap.attributions == (qre.ATTRIBUTION,)  # NVIS is credited once it types a tree
    xy = _xy(centre, (850, -100), (500, -100), (-250, -100), (0, 0), (950, 930))
    where = vmap.at(xy)
    assert vmap.codes(where).tolist() == ["RE12.8.9", "non-remnant", "non-remnant", "water", "MVS58"]
    # 100 m into the paddock takes the brush box's family; 350 m from any RE is a paddock gum, a tree in the dam too;
    # north of the border is NVIS's.
    assert vmap.families(xy, np.full(5, 15.0), where).tolist() == [WET, WET, DRY_SMOOTH, DRY_SMOOTH, WATTLE]
    # It types trees only: every made-up tree stays, and no height is capped below a forest's.
    assert vmap.keep_made_up(xy, None, None, mask_agreed=False).all()
    assert (vmap.height_caps(where) == species.FOREST_HEIGHT_M).all()
    assert len(vmap) == 2 + 2 and vmap.attributions == (qre.ATTRIBUTION,) + _Nvis.attributions


def test_an_re_naming_three_trees_draws_each_about_a_third_and_always_the_same_one(gap):
    path, centre = gap
    res = qre.RegionalEcosystems(str(path), MGA56)
    res.load_corridor(_xy(centre, (-800, -700), (-800, 700)), 150.0, halo_m=species.QLD_RE_NEAREST_M)
    vmap = species.QldReMap(res)
    rng = np.random.default_rng(3)
    xy = centre + np.column_stack([rng.uniform(-980, -620, 3000), rng.uniform(-700, 700, 3000)])
    fams = vmap.families(xy, np.full(len(xy), 15.0))
    share = {f: float(np.mean(fams == f)) for f in (DRY_SMOOTH, SHE_OAK, TEA_TREE)}
    assert sum(share.values()) == pytest.approx(1.0)
    assert all(0.28 < s < 0.39 for s in share.values()), share
    # By where it stands, not by a generator: the same tree is the same family however it's asked.
    assert np.array_equal(vmap.families(xy[::-1], np.full(len(xy), 5.0))[::-1], fams)
    assert vmap.attributions == ()


def test_at_the_border_the_svtm_hands_over_to_the_res_and_they_to_nvis(tmp_path):
    """Near Wallangarra: SVTM heath west of the centre, brush box east of it, both maps blank north of it."""
    centre = np.array(Transformer.from_crs(7844, MGA56, always_xy=True).transform(151.93, -28.92))
    cells = np.full((400, 400), svtm.NO_DATA, dtype=np.uint16)
    cells[100:, :200] = 1083
    ex, ny = Transformer.from_crs(MGA56, svtm.EPSG, always_xy=True).transform(*centre)
    (tmp_path / "nsw").mkdir()
    with rasterio.open(tmp_path / "nsw" / "svtm.tif", "w", driver="GTiff", width=400, height=400, count=1,
                       dtype="uint16", crs="EPSG:3308", nodata=svtm.NO_DATA,
                       transform=from_origin(ex - 1000, ny + 1000, 5, 5)) as dst:
        dst.write(cells, 1)
    with open(tmp_path / "nsw" / "svtm.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["PCTID", "PCTName", "vegClass", "vegForm"])
        w.writerow([1083, "Blue Mountains Heath", "Sydney Montane Heaths", "Heathlands"])
    re_cells = np.zeros((200, 200))
    re_cells[50:, 100:] = BRUSH_BOX
    (tmp_path / "qld").mkdir()
    re_path = _re_mirror(tmp_path / "qld", centre, re_cells)

    line = _xy(centre, (-900, -400), (900, -400), (900, 900))
    s = svtm.Svtm(str(tmp_path / "nsw" / "svtm.tif"), MGA56)
    s.load_corridor(line, 100.0, halo_m=species.SVTM_NEAREST_M)
    r = qre.RegionalEcosystems(str(re_path), MGA56)
    r.load_corridor(line, 100.0, halo_m=species.QLD_RE_NEAREST_M)
    vmap = species.SvtmMap(s, species.QldReMap(r, _Nvis(), attributions=(qre.ATTRIBUTION,)),
                           attributions=(svtm.ATTRIBUTION,))
    xy = _xy(centre, (-600, -400), (600, -400), (900, 850))
    where = vmap.at(xy)
    assert vmap.codes(where).tolist() == ["PCT1083", "RE12.8.9", "MVS58"]
    assert vmap.families(xy[:2], np.full(2, 15.0), where[:2]).tolist() == [TEA_TREE, WET]
    assert vmap.attributions == (svtm.ATTRIBUTION, qre.ATTRIBUTION)  # NVIS hasn't typed a tree yet
    assert vmap.families(xy, np.full(3, 15.0), where).tolist() == [TEA_TREE, WET, WATTLE]
    assert vmap.attributions == (svtm.ATTRIBUTION, qre.ATTRIBUTION) + _Nvis.attributions
    assert len(vmap) == 1 + 1 + 2  # a PCT, an RE and NVIS's two


# -- The region: the REs only where the road is in Queensland ---------------------------------------------------------

def _nvis_mirror(folder, centre, value=13):
    nx, ny = Transformer.from_crs(MGA56, nvis.EPSG, always_xy=True).transform(*centre)
    path = folder / "mvs.tif"
    with rasterio.open(path, "w", driver="GTiff", width=200, height=200, count=1, dtype="uint8",
                       crs=f"EPSG:{nvis.EPSG}", transform=from_origin(nx - 10_000, ny + 10_000, 100, 100)) as dst:
        dst.write(np.full((200, 200), value, dtype=np.uint8), 1)
    return path


def test_the_mainland_region_types_by_the_res_in_queensland_only(gap, tmp_path):
    path, centre = gap
    vegetation = regions.australia(56).vegetation
    nv = _nvis_mirror(tmp_path, centre)
    settings = SimpleNamespace(nvis_source=str(nv), svtm_source="", qld_re_source=str(path))
    inside = vegetation(_xy(centre, (-300, 0), (300, 0)), 1000.0, settings)
    assert isinstance(inside, species.QldReMap)
    assert inside.families(_xy(centre, (-900, 0), (900, 0), (0, 950)), np.full(3, 15.0)).tolist()[1:] == [WET, WATTLE]
    # A corridor wholly outside Queensland (off the grid) is NVIS's; without NVIS, nothing.
    assert isinstance(vegetation(_xy(centre, (-300, 5000), (300, 5000)), 60.0, settings), species.NvisMap)
    assert vegetation(_xy(centre, (-300, 5000), (300, 5000)), 60.0,
                      SimpleNamespace(nvis_source="", svtm_source="", qld_re_source=str(path))) is None
    # Without the RE mirror, or settings that predate it, Queensland is NVIS's as before.
    for s in (SimpleNamespace(nvis_source=str(nv), svtm_source="", qld_re_source=""),
              SimpleNamespace(nvis_source=str(nv), svtm_source="")):
        assert isinstance(vegetation(_xy(centre, (-300, 0), (300, 0)), 60.0, s), species.NvisMap)


def test_an_unreadable_re_mirror_leaves_the_trees_to_nvis_with_a_warning(gap, tmp_path, caplog):
    _, centre = gap
    nv = _nvis_mirror(tmp_path, centre)
    settings = SimpleNamespace(nvis_source=str(nv), svtm_source="", qld_re_source=str(tmp_path / "missing.tif"))
    vmap = regions.australia(56).vegetation(_xy(centre, (-300, 0), (300, 0)), 60.0, settings)
    assert isinstance(vmap, species.NvisMap) and "Queensland RE unavailable" in caplog.text


# -- One read a build, and the ground classes as they were ------------------------------------------------------------

@pytest.fixture
def long_gap(tmp_path):
    """A 7 km square of REs (10 m) in patches, with an NVIS mirror, and a winding 5 km road across it."""
    rng = np.random.default_rng(7)
    centre = np.array(Transformer.from_crs(7844, MGA56, always_xy=True).transform(*GAP))
    coarse = rng.choice(np.array([FRINGE, BRUSH_BOX, CLEARED, CLEARED, WATER]), size=(20, 20))
    cells = np.kron(coarse, np.ones((37, 37), dtype=coarse.dtype))[:700, :700]
    cells[:60] = qre.NO_DATA
    path = _re_mirror(tmp_path, centre, cells)
    s = np.linspace(0, 1, 60)
    line = np.column_stack([centre[0] - 2500 + 5000 * s, centre[1] - 1500 + 2600 * s + 600 * np.sin(6 * s)])
    return SimpleNamespace(re=str(path), nvis=str(_nvis_mirror(tmp_path, centre, value=98)), line=line)


def _pts(line, rng, reach_m, n=3000):
    import shapely

    corridor = shapely.LineString(line).buffer(reach_m)
    w, s, e, n_ = corridor.bounds
    xy = np.column_stack([rng.uniform(w, e, n * 3), rng.uniform(s, n_, n * 3)])
    return xy[shapely.contains_xy(corridor, xy[:, 0], xy[:, 1])][:n]


def test_an_re_subset_is_what_its_own_read_gives_and_the_evc_reader_is_unchanged(long_gap, monkeypatch):
    monkeypatch.setattr(evc, "BLOCK", 128)  # several blocks along the road
    big = qre.RegionalEcosystems(long_gap.re, MGA56)
    big.load_corridor(long_gap.line, reach.GROUND_M, halo_m=species.QLD_RE_NEAREST_M)
    assert len(big.blocks) > 1 and big.halo == 20
    pts = _pts(long_gap.line, np.random.default_rng(1), reach.GROUND_M)
    for reach_m, halo_m in ((TREES_M, species.QLD_RE_NEAREST_M), (reach.GROUND_M, 0.0), (60.0, 30.0)):
        own = qre.RegionalEcosystems(long_gap.re, MGA56)
        own.load_corridor(long_gap.line, reach_m, halo_m=halo_m)
        cut = big.subset(long_gap.line, reach_m, halo_m)
        assert list(cut.blocks) == list(own.blocks) and cut.halo == own.halo
        assert all(np.array_equal(cut.blocks[k], own.blocks[k]) for k in own.blocks)
    # Without a halo, a block is what the reader read before halos: the same window, the same numbers.
    plain = qre.RegionalEcosystems(long_gap.re, MGA56)
    plain.load_corridor(long_gap.line, reach.GROUND_M)
    assert plain.halo == 0 and all(b.shape == (128, 128) for b in plain.blocks.values())
    assert np.array_equal(plain.numbers(*pts.T), big.numbers(*pts.T))
    with pytest.raises(ValueError):
        big.subset(long_gap.line, reach.GROUND_M + 3000)


class _Cover:
    """WorldCover without the network: tree cover everywhere."""

    def __init__(self, *a, **k):
        pass

    def load_corridor(self, *a, **k):
        pass

    def classes(self, x, y):
        return np.full(len(x), 10, dtype=np.int32)


def test_the_ground_and_the_trees_read_the_res_once_and_the_ground_is_as_it_was(long_gap, monkeypatch):
    monkeypatch.setattr(worldcover, "WorldCover", _Cover)
    corridor_memo.clear()
    settings = SimpleNamespace(nvis_source=long_gap.nvis, svtm_source="", evc_source="", clum_source="",
                               qld_re_source=long_gap.re, cache_dir=None)
    elevation = lambda x, y: np.full(len(x), 300.0)  # noqa: E731
    # The ground's classes as the mesh stage read them before the read was shared: the REs at its reach, no halo.
    old = qre.RegionalEcosystems(long_gap.re, MGA56)
    old.load_corridor(long_gap.line, reach.GROUND_M)
    classes = {n: landcover.qld_re_class(r.re1, r.bvg, r.description, r.structure, r.wetland)
               for n, r in old.table.items()}
    old_ground = landcover.state_classes(old.numbers, classes, no_data=qre.NO_DATA)

    reads = {"n": 0}
    real = qre.RegionalEcosystems.load_corridor

    def counted(self, *a, **k):
        reads["n"] += 1
        time.sleep(0.05)  # widen the window in which the other thread could read too
        return real(self, *a, **k)

    monkeypatch.setattr(qre.RegionalEcosystems, "load_corridor", counted)
    region, out = regions.australia(56), {}
    threads = [threading.Thread(target=lambda: out.update(trees=region.vegetation(long_gap.line, TREES_M, settings))),
               threading.Thread(target=lambda: out.update(ground=region.grass(long_gap.line, reach.GROUND_M, settings,
                                                                               elevation=elevation)))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert reads["n"] == 1
    assert isinstance(out["trees"], species.QldReMap) and qre.ATTRIBUTION in out["trees"].attributions

    pts = _pts(long_gap.line, np.random.default_rng(2), reach.GROUND_M)
    new_ground = regions._qld_re_ground(long_gap.re, long_gap.line, reach.GROUND_M, MGA56)[0]
    assert np.array_equal(new_ground(pts[:, 0], pts[:, 1]), old_ground(pts[:, 0], pts[:, 1]))
    assert np.array_equal(out["ground"].classes(pts), _plain_ground(long_gap, settings, elevation, monkeypatch, pts))

    # The trees' map from the shared read is the one a read of its own gives.
    corridor_memo.clear()
    mine = qre.RegionalEcosystems(long_gap.re, MGA56)
    real(mine, long_gap.line, TREES_M, halo_m=species.QLD_RE_NEAREST_M)
    own = species.QldReMap(mine)
    xy = _pts(long_gap.line, np.random.default_rng(3), reach.SCENERY_M)
    h = np.full(len(xy), 12.0)
    assert len(out["trees"]) >= len(own) > 0
    assert np.array_equal(out["trees"].families(xy, h), own.families(xy, h))  # NVIS (all cleared) types nothing


def _plain_ground(long_gap, settings, elevation, monkeypatch, pts):
    """The ground's classes with the RE read of its own (no memo), as before."""
    monkeypatch.setattr(regions, "_qld_re_corridor", _own_read)
    corridor_memo.clear()
    return regions.australia(56).grass(long_gap.line, reach.GROUND_M, settings, elevation=elevation).classes(pts)


def _own_read(source, epsg, centre_xy, reach_m, halo_m=0.0):
    reader = qre.RegionalEcosystems(source, epsg)
    reader.load_corridor(centre_xy, reach_m, halo_m=halo_m)
    return reader
