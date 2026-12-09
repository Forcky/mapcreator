"""The mainland's ground classes from the state maps (MAINLAND_GRASS phase 2): NSW's SVTM and Victoria's EVCs ahead
of NVIS, with NVIS where they say nothing or aren't mirrored."""

import csv
import gzip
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
from mapcreator.core import landcover
from mapcreator.core.grass import (ALPINE, BARE, BARE_RED, CHENOPOD, CHENOPOD_W, CROP, FOREST, HEATH, MULGA,
                                   PASTURE, SALT, SCRUB_RED, TUSSOCK, WET, WOODLAND)
from mapcreator.core.landcover import CLEARED
from mapcreator.providers.dcceew import nvis
from mapcreator.providers.nsw import svtm
from mapcreator.providers.vic import evc

TREE, SHRUB, GRASS_WC, BARE_WC, MOSS = 10, 20, 30, 60, 100


def _classify(mvs, state, wc=SHRUB, clum_code=None, elevation=None, arid=False):
    """One point's class, with a state map's class."""
    return landcover.classify(np.array([mvs]), np.array([wc]),
                              None if elevation is None else np.array([elevation], dtype=float),
                              None if clum_code is None else np.array([clum_code]), arid=arid,
                              state=np.array([state], dtype=object))[0]


# -- NSW's SVTM: formations and classes -> ground classes -------------------------------------------------------------

# Every formation of release C2.0.M2.2's table (1,687 PCTs), with its class.
SVTM_FORMATIONS = {
    "Rainforests": FOREST,
    "Wet Sclerophyll Forests (Shrubby sub-formation)": FOREST,
    "Wet Sclerophyll Forests (Grassy sub-formation)": WOODLAND,
    "Dry Sclerophyll Forests (Shrubby sub-formation)": FOREST,
    "Dry Sclerophyll Forests (Shrub/grass sub-formation)": WOODLAND,
    "Forested Wetlands": FOREST,
    "Grassy Woodlands": WOODLAND,
    "Semi-arid Woodlands (Grassy sub-formation)": WOODLAND,
    "Semi-arid Woodlands (Shrubby sub-formation)": SCRUB_RED,
    "Grasslands": TUSSOCK,
    "Heathlands": HEATH,
    "Alpine Complex": ALPINE,
    "Freshwater Wetlands": WET,
    "Saline Wetlands": WET,
    "Arid Shrublands (Chenopod sub-formation)": CHENOPOD,
    "Arid Shrublands (Acacia sub-formation)": MULGA,
    "Not classified": CLEARED,
}


@pytest.mark.parametrize("formation,key", SVTM_FORMATIONS.items())
def test_every_svtm_formation_has_a_class(formation, key):
    assert landcover.svtm_class(formation, "Some class") == key


@pytest.mark.parametrize("formation,veg_class,key", [
    ("Alpine Complex", "Alpine Herbfields", ALPINE),
    ("Alpine Complex", "Alpine Heaths", ALPINE),
    ("Alpine Complex", "Alpine Fjaeldmarks", ALPINE),
    ("Alpine Complex", "Alpine Bogs and Fens", WET),
    ("Saline Wetlands", "Saltmarshes", WET),
    ("Saline Wetlands", "Mangrove Swamps", FOREST),
    ("Saline Wetlands", "Inland Saline Lakes", SALT),
    ("Forested Wetlands", "Inland Riverine Forests", WOODLAND),
    ("Forested Wetlands", "Coastal Swamp Forests", FOREST),
    ("Arid Shrublands (Acacia sub-formation)", "Gibber Transition Shrublands", CHENOPOD_W),
    ("Heathlands", "Sydney Montane Heaths", HEATH),
    ("Freshwater Wetlands", "Coastal Heath Swamps", HEATH),  # wet heath, not open wetland
    ("Freshwater Wetlands", "Montane Bogs and Fens", WET),
    ("Freshwater Wetlands", "Coastal Freshwater Lagoons", WET),
    ("Grassy Woodlands", "Subalpine Woodlands", WOODLAND),
])
def test_svtm_classes_that_differ_from_their_formation(formation, veg_class, key):
    assert landcover.svtm_class(formation, veg_class) == key


# Every SVTM vegetation class named a heath (the SVTM C2.0.M2.2's own table, Dec 2026): heath, but alpine heath
# is alpine, as every alpine class is.
SVTM_HEATHS = [
    ("Heathlands", "Coastal Headland Heaths", HEATH),
    ("Heathlands", "Northern Montane Heaths", HEATH),
    ("Heathlands", "South Coast Heaths", HEATH),
    ("Heathlands", "Southern Montane Heaths", HEATH),
    ("Heathlands", "Sydney Coastal Heaths", HEATH),
    ("Heathlands", "Sydney Montane Heaths", HEATH),
    ("Heathlands", "Wallum Sand Heaths", HEATH),
    ("Freshwater Wetlands", "Coastal Heath Swamps", HEATH),
    ("Alpine Complex", "Alpine Heaths", ALPINE),
]


@pytest.mark.parametrize("formation,veg_class,key", SVTM_HEATHS)
def test_every_svtm_heath_class_is_heath(formation, veg_class, key):
    assert landcover.svtm_class(formation, veg_class) == key


def test_lady_wakehurst_drives_svtm_classes_stay_forest():
    # Every class the SVTM maps within 250 m of the drive (C2.0.M2.2, Dec 2026) bar the cleared road reserve and a
    # sliver of headland heath: wet and dry sclerophyll forest and rainforest, the seacliff banksia-bangalay forest
    # among them. The SVTM's 5 m mapping wins over NVIS's 100 m banksia woodland there.
    for formation, veg_class in [
            ("Wet Sclerophyll Forests (Shrubby sub-formation)", "North Coast Wet Sclerophyll Forests"),
            ("Rainforests", "Subtropical Rainforests"), ("Rainforests", "Littoral Rainforests"),
            ("Rainforests", "Northern Warm Temperate Rainforests"),
            ("Dry Sclerophyll Forests (Shrubby sub-formation)", "Sydney Coastal Dry Sclerophyll Forests")]:
        assert landcover.svtm_class(formation, veg_class) == FOREST, veg_class
    assert landcover.svtm_class("Wet Sclerophyll Forests (Grassy sub-formation)",
                                "Northern Hinterland Wet Sclerophyll Forests") == WOODLAND
    assert landcover.svtm_class("Heathlands", "Coastal Headland Heaths") == HEATH


def test_an_unknown_svtm_formation_leaves_the_point_to_nvis():
    assert landcover.svtm_class("Some future formation", "Some class") == ""


# -- Victoria's EVCs: names and groups -> ground classes --------------------------------------------------------------

# Each EVC group of the layer, with its class where an EVC's name doesn't say otherwise.
EVC_GROUPS = {
    "Rainforests": FOREST, "Wet or Damp Forests": FOREST, "Lowland Forests": FOREST, "Dry Forests": FOREST,
    "Riparian Scrubs or Swampy Scrubs and Woodlands": FOREST,
    "Box Ironbark Forests or dry/lower fertility Woodlands": WOODLAND, "Plains Woodlands or Forests": WOODLAND,
    "Lower Slopes or Hills Woodlands": WOODLAND, "Herb-rich Woodlands": WOODLAND,
    "Riverine Grassy Woodlands or Forests": WOODLAND, "Montane Grasslands, Shrublands or Woodlands": WOODLAND,
    "Heathy Woodlands": HEATH, "Heathlands": HEATH, "Coastal Scrubs Grasslands and Woodlands": HEATH,
    "Rocky Outcrop or Escarpment Scrubs": HEATH, "Wetlands": WET, "Salt-tolerant and/or succulent Shrublands": WET,
    "Plains Grasslands and Chenopod Shrublands": TUSSOCK, "Mallee": SCRUB_RED,
    "Sub-alpine Grasslands, Shrublands or Woodlands": ALPINE,
}


def test_each_evc_group_has_a_class():
    assert landcover.EVC_GROUP == EVC_GROUPS


@pytest.mark.parametrize("name,group,key", [
    # The Great Alpine Road's treeless alpine and sub-alpine EVCs (MAINLAND_GRASS §3c), and the snow gum.
    ("Alpine Grassy Heathland", "Heathlands", ALPINE),
    ("Sub-alpine Treeless Vegetation", "Sub-alpine Grasslands, Shrublands or Woodlands", ALPINE),
    ("Sub-alpine Shrubland", "Sub-alpine Grasslands, Shrublands or Woodlands", ALPINE),
    ("Alpine Grassland", "Sub-alpine Grasslands, Shrublands or Woodlands", ALPINE),
    ("Alpine Rocky Outcrop Heathland/Alpine Dwarf Heathland Mosaic", "Heathlands", ALPINE),
    ("Sub-alpine Wet Heathland", "Heathlands", ALPINE),
    ("Sub-alpine Woodland", "Sub-alpine Grasslands, Shrublands or Woodlands", WOODLAND),
    ("Alpine Valley Peatland", "Wetlands", WET),
    ("Alpine Fen", "Sub-alpine Grasslands, Shrublands or Woodlands", WET),
    ("Alpine Crag Complex", "No native vegetation recorded", ALPINE),
    # Heath.
    ("Heathy Woodland", "Heathy Woodlands", HEATH),
    ("Sand Heathland", "Heathlands", HEATH),
    ("Damp Heath Scrub", "Heathlands", HEATH),
    ("Coast Banksia Woodland", "Coastal Scrubs Grasslands and Woodlands", HEATH),
    ("Banksia Woodland", "Lowland Forests", HEATH),
    ("Heathy Dry Forest", "Dry Forests", FOREST),
    ("Heathy Mallee", "Mallee", SCRUB_RED),
    ("Rocky Outcrop Shrubland", "Rocky Outcrop or Escarpment Scrubs", HEATH),
    ("Montane Rocky Shrubland", "Montane Grasslands, Shrublands or Woodlands", HEATH),
    # Wet ground: swampy creek lines (Wallan), sedgy woodland, saltmarsh; swamp forest stays forest.
    ("Swampy Riparian Complex", "Riparian Scrubs or Swampy Scrubs and Woodlands", WET),
    ("Swamp Scrub", "Riparian Scrubs or Swampy Scrubs and Woodlands", WET),
    ("Plains Sedgy Woodland", "Plains Woodlands or Forests", WET),
    ("Lignum Swampy Woodland", "Riverine Grassy Woodlands or Forests", WET),
    ("Plains Grassy Wetland", "Wetlands", WET),
    ("Coastal Saltmarsh/Mangrove Shrubland Mosaic", "Salt-tolerant and/or succulent Shrublands", WET),
    ("Riverine Swamp Forest", "Riverine Grassy Woodlands or Forests", FOREST),
    ("Mangrove Shrubland", "Salt-tolerant and/or succulent Shrublands", FOREST),
    # Grassy forest and woodland; grassland; the Dandenongs' and Hotham's forests.
    ("Grassy Dry Forest", "Dry Forests", WOODLAND),
    ("Valley Grassy Forest", "Dry Forests", WOODLAND),
    ("Plains Grassy Woodland/Gilgai Wetland Mosaic", "Plains Woodlands or Forests", WOODLAND),
    ("Plains Grassland", "Plains Grasslands and Chenopod Shrublands", TUSSOCK),
    ("Montane Grassland", "Montane Grasslands, Shrublands or Woodlands", TUSSOCK),
    ("Coastal Tussock Grassland", "Coastal Scrubs Grasslands and Woodlands", TUSSOCK),
    ("Herb-rich Foothill Forest", "Dry Forests", FOREST),
    ("Shrubby Foothill Forest", "Dry Forests", FOREST),
    ("Wet Forest", "Wet or Damp Forests", FOREST),
    ("Montane Dry Woodland", "Montane Grasslands, Shrublands or Woodlands", WOODLAND),
    ("Riparian Forest", "Riparian Scrubs or Swampy Scrubs and Woodlands", FOREST),
    ("Cool Temperate Rainforest", "Rainforests", FOREST),
    # The arid west: mallee, chenopods, salt lakes.
    ("Woorinen Sands Mallee", "Mallee", SCRUB_RED),
    ("Chenopod Mallee", "Mallee", CHENOPOD_W),
    ("Low Chenopod Shrubland", "Plains Grasslands and Chenopod Shrublands", CHENOPOD),
    ("Riverine Chenopod Woodland", "Riverine Grassy Woodlands or Forests", CHENOPOD_W),
    ("Samphire Shrubland", "Salt-tolerant and/or succulent Shrublands", CHENOPOD),
    ("Saline Lake Aggregate", "Salt-tolerant and/or succulent Shrublands", SALT),
    # Not native: sand and rock are bare ground; water and the unknown leave the point to NVIS.
    ("Sandy Beach", "No native vegetation recorded", BARE),
    ("Dunes", "No native vegetation recorded", BARE),
    ("Bare Rock/Ground", "No native vegetation recorded", BARE),
    ("Water Body - Fresh", "No native vegetation recorded", ""),
    ("Unknown/Unclassified", "No native vegetation recorded", ""),
])
def test_evc_names_and_groups_give_their_classes(name, group, key):
    assert landcover.evc_class(name, group) == key


def test_an_unknown_evc_group_leaves_the_point_to_nvis():
    assert landcover.evc_class("Some Future Vegetation", "Some future group") == ""


# -- The state step in classify -------------------------------------------------------------------------------------

def test_a_state_class_takes_nvis_place_and_a_gap_leaves_nvis():
    assert _classify(98, HEATH) == HEATH  # NVIS says cleared; the state map has heath there
    assert _classify(3, TUSSOCK) == TUSSOCK  # NVIS says wet sclerophyll forest
    assert _classify(3, "") == FOREST  # the state map says nothing: NVIS
    assert _classify(3, WET, wc=GRASS_WC) == WET


def test_cleared_by_the_state_map_is_cleared_land_for_land_use():
    # SVTM's "Not classified" in NVIS's forest cell: CLUM's cropping makes it crop, its pasture pasture.
    assert _classify(3, CLEARED, clum_code=331) == CROP
    assert _classify(3, CLEARED, clum_code=325) == PASTURE
    assert _classify(3, CLEARED) == PASTURE
    # Under trees in a national park it's the road reserve generalised, so forest, as for NVIS's cleared land.
    assert _classify(3, CLEARED, wc=TREE, clum_code=113) == FOREST
    # A state map's native class is never cleared land: cropping doesn't overrule it, a paddock in it still is one.
    assert _classify(98, WOODLAND, clum_code=331) == WOODLAND
    assert _classify(98, WOODLAND, wc=GRASS_WC, clum_code=331) == CROP


def test_state_maps_name_alpine_so_the_height_rule_is_only_for_nvis():
    assert _classify(37, ALPINE, elevation=1700) == ALPINE
    assert _classify(37, TUSSOCK, elevation=1700) == TUSSOCK  # montane grassland stays grassland
    assert _classify(37, HEATH, elevation=1500) == HEATH
    assert _classify(37, "", elevation=1700) == ALPINE  # no state class: the height rule as before
    assert _classify(37, ALPINE, elevation=900) == ALPINE  # alpine below 1,300 m where the map says so
    # Bare rock seen by WorldCover in the state map's alpine country is alpine ground; elsewhere it's bare.
    assert _classify(37, ALPINE, wc=BARE_WC, elevation=1800) == ALPINE
    assert _classify(37, FOREST, wc=BARE_WC, elevation=1800) == BARE
    assert _classify(37, FOREST, wc=MOSS, elevation=1800) == FOREST


def test_state_classes_take_their_arid_forms():
    assert _classify(98, WOODLAND, arid=True) == MULGA
    assert _classify(98, FOREST, wc=BARE_WC, arid=True) == BARE_RED
    assert _classify(98, CHENOPOD, arid=True) == CHENOPOD


def test_state_classes_sampler_names_each_number():
    numbers = {1: FOREST, 2: HEATH, 0: CLEARED}
    sampler = landcover.state_classes(lambda x, y: np.array([0, 1, 2, 3, 65535, -1]), numbers, no_data=65535)
    assert sampler(np.zeros(6), np.zeros(6)).tolist() == [CLEARED, FOREST, HEATH, "", "", ""]


def test_along_a_border_each_state_classes_its_own_side_and_only_those_used_are_credited():
    a = landcover.state_classes(lambda x, y: np.where(x < 0, 1, 9), {1: HEATH})
    b = landcover.state_classes(lambda x, y: np.where(x > 0, 2, 0), {2: ALPINE}, no_data=0)
    never = landcover.state_classes(lambda x, y: np.zeros(len(x), dtype=int), {}, no_data=0)
    gmap = landcover.RasterGroundMap(lambda x, y: np.full(len(x), 3), states=((a, "A"), (never, "N"), (b, "B")),
                                     attributions=("NVIS",))
    assert gmap.attributions == ("NVIS",)  # nothing classed yet
    assert gmap.classes(np.column_stack([[-5.0, 0.0, 5.0], np.zeros(3)])).tolist() == [HEATH, FOREST, ALPINE]
    assert gmap.attributions == ("NVIS", "A", "B")
    plain = landcover.RasterGroundMap(lambda x, y: np.full(len(x), 3))
    assert plain.state(np.zeros(2), np.zeros(2)) is None and plain.classes(np.zeros((2, 2))).tolist() == [FOREST] * 2


# -- The providers and the region: mirrored, missing, unreadable -----------------------------------------------------

MGA55 = 28355


def _nvis(tmp_path, centre, epsg, value=98):
    ex, ny = Transformer.from_crs(epsg, nvis.EPSG, always_xy=True).transform(*centre)
    path = tmp_path / "mvs.tif"
    with rasterio.open(path, "w", driver="GTiff", width=60, height=60, count=1, dtype="uint8",
                       crs=f"EPSG:{nvis.EPSG}", transform=from_origin(ex - 3000, ny + 3000, 100, 100)) as dst:
        dst.write(np.full((60, 60), value, dtype=np.uint8), 1)
    return path


@pytest.fixture
def evc_mirror(tmp_path):
    """A 2 km square EVC grid (10 m, EPSG:3111) round a point near Mt Hotham (MGA55): Alpine Grassland (1001) to the
    west, nothing (cleared or not native) in the middle, Sub-alpine Woodland (43) to the east; NVIS all cleared."""
    centre = np.array([510_000.0, 5_903_000.0])
    ex, ny = Transformer.from_crs(MGA55, evc.EPSG, always_xy=True).transform(*centre)
    cells = np.zeros((200, 200), dtype=np.uint16)
    cells[:, :80] = 1001
    cells[:, 120:] = 43
    path = tmp_path / "evc.tif"
    with rasterio.open(path, "w", driver="GTiff", width=200, height=200, count=1, dtype="uint16",
                       crs=f"EPSG:{evc.EPSG}", nodata=evc.NO_DATA, transform=from_origin(ex - 1000, ny + 1000, 10, 10),
                       tiled=True, blockxsize=128, blockysize=128) as dst:
        dst.write(cells, 1)
    with open(tmp_path / "evc.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["evc", "name", "group", "subgroup"])
        w.writerow([1001, "Alpine Grassland", "Sub-alpine Grasslands, Shrublands or Woodlands", ""])
        w.writerow([43, "Sub-alpine Woodland", "Sub-alpine Grasslands, Shrublands or Woodlands", ""])
    return path, centre, _nvis(tmp_path, centre, MGA55)


@pytest.fixture
def svtm_mirror(tmp_path):
    """A 2 km square SVTM grid (5 m, EPSG:3308) round a point in the Blue Mountains (MGA56): heath (PCT 1083) to the
    west, "Not classified" (0) in the middle, outside NSW (no data) to the east; NVIS all wet sclerophyll forest."""
    centre = np.array([280_000.0, 6_270_000.0])
    ex, ny = Transformer.from_crs(28356, svtm.EPSG, always_xy=True).transform(*centre)
    cells = np.zeros((400, 400), dtype=np.uint16)
    cells[:, :160] = 1083
    cells[:, 240:] = svtm.NO_DATA
    path = tmp_path / "svtm.tif"
    with rasterio.open(path, "w", driver="GTiff", width=400, height=400, count=1, dtype="uint16", crs="EPSG:3308",
                       nodata=svtm.NO_DATA, transform=from_origin(ex - 1000, ny + 1000, 5, 5)) as dst:
        dst.write(cells, 1)
    with open(tmp_path / "svtm.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["PCTID", "PCTName", "vegClass", "vegForm"])
        w.writerow([0, "Not classified", "Not classified", "Not classified"])
        w.writerow([1083, "Blue Mountains Heath", "Sydney Montane Heaths", "Heathlands"])
    return path, centre, _nvis(tmp_path, centre, 28356, value=3)


class _Cover:
    """WorldCover without the network: shrubland everywhere."""

    def __init__(self, *a, **k):
        pass

    def load_corridor(self, *a, **k):
        pass

    def classes(self, x, y):
        return np.full(np.shape(x), SHRUB, dtype=np.int32)


@pytest.fixture
def no_network(monkeypatch):
    from mapcreator.providers.esa import worldcover

    monkeypatch.setattr(worldcover, "WorldCover", _Cover)


def _ground(epsg, centre, settings, caplog):
    line = np.column_stack([centre[0] + np.linspace(-800, 800, 17), np.full(17, centre[1])])
    with caplog.at_level(logging.WARNING):
        return regions._mainland_grass(epsg)(line, 300.0, settings, elevation=lambda x, y: np.full(len(x), 1750.0))


def _xy(centre, *dx):
    return np.column_stack([centre[0] + np.array(dx, dtype=float), np.full(len(dx), centre[1])])


@pytest.mark.parametrize("town,lon,lat,state", [
    ("Melbourne", 144.96, -37.81, "VICTORIA"), ("Mt Hotham", 147.15, -36.98, "VICTORIA"),
    ("Mildura", 142.16, -34.21, "VICTORIA"), ("Wodonga", 146.89, -36.13, "VICTORIA"),
    ("Echuca", 144.75, -36.15, "VICTORIA"), ("Mallacoota", 149.75, -37.56, "VICTORIA"),
    ("Albury", 146.92, -36.07, "NSW"), ("Moama", 144.76, -36.11, "NSW"), ("Eden", 149.9, -37.07, "NSW"),
    ("Springwood", 150.57, -33.7, "NSW"), ("Canberra", 149.13, -35.28, "NSW"), ("Thredbo", 148.3, -36.5, "NSW"),
    ("Broken Hill", 141.47, -31.95, "NSW"), ("Tweed Heads", 153.54, -28.18, "NSW"),
    ("Brisbane", 153.03, -27.47, None), ("Goondiwindi", 150.31, -28.55, None), ("Warwick", 152.03, -28.21, None),
    ("Adelaide", 138.6, -34.93, None),
])
def test_the_state_outlines_put_towns_on_their_side_of_the_border(town, lon, lat, state):
    from mapcreator.regions import states

    assert {s for s in ("VICTORIA", "NSW") if states.may_be_in(getattr(states, s), [lon], [lat])} == \
        ({state} if state else set())


def test_the_evc_reader_loads_the_corridor_and_names_each_evc(evc_mirror):
    path, centre, _ = evc_mirror
    source = evc.Evcs(str(path), MGA55)
    source.load_corridor(centre[None], 300.0)
    assert source.table[1001].name == "Alpine Grassland"
    assert source.evcs(*_xy(centre, -700, 0, 700, 50_000).T).tolist() == [1001, evc.NO_DATA, 43, evc.NO_DATA]


def test_victorias_evcs_give_alpine_and_woodland_and_nvis_the_rest(evc_mirror, tmp_path, no_network, caplog):
    path, centre, nv = evc_mirror
    settings = SimpleNamespace(nvis_source=str(nv), clum_source="", evc_source=str(path), cache_dir=tmp_path)
    gmap = _ground(MGA55, centre, settings, caplog)
    # Alpine grassland, then nothing (NVIS's cleared land at 1,750 m is pasture, which the height rule leaves),
    # then the snow gum woodland, which the height rule would have left alone too.
    assert gmap.classes(_xy(centre, -700, 0, 700)).tolist() == [ALPINE, PASTURE, WOODLAND]
    assert evc.ATTRIBUTION in gmap.attributions and gmap.notes == ("CLUM not configured",)
    assert "EVC" not in caplog.text


def test_without_the_evc_mirror_victoria_is_nvis_with_a_warning(evc_mirror, tmp_path, no_network, caplog):
    path, centre, nv = evc_mirror
    for source, note in (("", "EVC not configured"), (str(tmp_path / "missing.tif"), "EVC unavailable")):
        caplog.clear()
        settings = SimpleNamespace(nvis_source=str(nv), clum_source="", evc_source=source, cache_dir=tmp_path)
        gmap = _ground(MGA55, centre, settings, caplog)
        assert gmap.notes == ("CLUM not configured", note) and evc.ATTRIBUTION not in gmap.attributions
        assert gmap.classes(_xy(centre, -700, 700)).tolist() == [PASTURE, PASTURE]
        assert any("EVC" in r.getMessage() and "from NVIS" in r.getMessage() for r in caplog.records)


def test_nsws_svtm_gives_heath_cleared_land_and_nvis_past_the_border(svtm_mirror, tmp_path, no_network, caplog):
    path, centre, nv = svtm_mirror
    settings = SimpleNamespace(nvis_source=str(nv), clum_source="", svtm_source=str(path), cache_dir=tmp_path)
    gmap = _ground(28356, centre, settings, caplog)
    # Heath; "Not classified" in NVIS's forest is cleared land (pasture without CLUM); outside NSW, NVIS's forest.
    assert gmap.classes(_xy(centre, -700, 0, 700)).tolist() == [HEATH, PASTURE, FOREST]
    assert svtm.ATTRIBUTION in gmap.attributions
    # No Victorian note for a road nowhere near Victoria.
    assert gmap.notes == ("CLUM not configured",)


def test_without_the_svtm_mirror_nsw_is_nvis_with_a_warning(svtm_mirror, tmp_path, no_network, caplog):
    _, centre, nv = svtm_mirror
    settings = SimpleNamespace(nvis_source=str(nv), clum_source="", svtm_source="", cache_dir=tmp_path)
    gmap = _ground(28356, centre, settings, caplog)
    assert gmap.notes == ("CLUM not configured", "SVTM not configured")
    assert gmap.classes(_xy(centre, -700, 0)).tolist() == [FOREST, FOREST]
    assert any("SVTM" in r.getMessage() for r in caplog.records)


def test_the_svtm_outside_nsw_is_not_credited(svtm_mirror, tmp_path, no_network, caplog):
    path, centre, nv = svtm_mirror
    settings = SimpleNamespace(nvis_source=str(nv), clum_source="", svtm_source=str(path), cache_dir=tmp_path)
    # A road just over the border: the SVTM's blocks reach into NSW, but no point of the road's ground is there.
    line = np.column_stack([centre[0] + np.linspace(500, 900, 5), np.full(5, centre[1])])
    gmap = regions._mainland_grass(28356)(line, 50.0, settings)
    assert gmap.classes(_xy(centre, 500, 700, 900)).tolist() == [FOREST] * 3
    assert svtm.ATTRIBUTION not in gmap.attributions


def test_the_state_maps_are_credited_in_attribution_txt_through_the_mesh_stage(evc_mirror, tmp_path, no_network,
                                                                              caplog):
    from dataclasses import asdict

    from mapcreator.pipeline import mesh_stage, track_stage
    from mapcreator.pipeline.workdir import WorkDir
    from mapcreator.providers.base import Attribution

    path, centre, nv = evc_mirror
    settings = SimpleNamespace(nvis_source=str(nv), clum_source="", evc_source=str(path), cache_dir=tmp_path)
    gmap = _ground(MGA55, centre, settings, caplog)
    gmap.materials(_xy(centre, -700, 0, 700), np.full(3, 10.0))  # as the mesh stage does, before it credits
    work = WorkDir(tmp_path / "work")
    work.write_json(mesh_stage.STAGE, "attributions.json", [asdict(a) for a in gmap.attributions])
    credited = track_stage._attributions(SimpleNamespace(attributions=()), work)
    assert evc.ATTRIBUTION in credited and all(isinstance(a, Attribution) for a in credited)
    assert "CC BY 4.0" in evc.ATTRIBUTION.line() and "Department of Energy, Environment and Climate Action" in \
        evc.ATTRIBUTION.line()


# -- The EVC mirror script, against a stand-in WFS --------------------------------------------------------------------

def _feature(fid, number, name, group, poly):
    return {"type": "Feature", "id": f"nv2005_evcbcs.{fid}", "geometry": shapely.geometry.mapping(poly),
            "properties": {"evc": number, "x_evcname": name, "x_groupname": group, "x_subgroupname": ""}}


def test_the_evc_mirror_pages_buckets_burns_and_checks(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "mirror_evc", Path(__file__).resolve().parents[1] / "scripts" / "mirror_evc.py")
    mirror = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mirror)
    # A small Victoria, so the grid is 8 x 6 km; two pages of three polygons.
    monkeypatch.setattr(mirror, "VICTORIA_LONLAT", (146.0, -37.05, 146.08, -37.0))
    monkeypatch.setattr(mirror, "PAGE", 2)
    transform, width, height = mirror.grid()
    x0, y0 = transform.c, transform.f
    polys = [
        _feature(1, 1001, "Alpine Grassland", "Sub-alpine Grasslands, Shrublands or Woodlands",
                 shapely.box(x0 + 100, y0 - 2000, x0 + 1500, y0 - 100)),
        _feature(2, 43, "Sub-alpine Woodland", "Sub-alpine Grasslands, Shrublands or Woodlands",
                 shapely.box(x0 + 2000, y0 - 2000, x0 + 4000, y0 - 100)),
        _feature(3, 0, " ", " ", shapely.box(x0 + 5000, y0 - 600, x0 + 5100, y0 - 500)),
    ]

    def get(params, tries=6):
        if params.get("resultType") == "hits":
            return b'<wfs:FeatureCollection numberMatched="3" numberReturned="0"/>'
        start = int(params["startIndex"])
        return json.dumps({"type": "FeatureCollection", "features": polys[start:start + 2]}).encode()

    monkeypatch.setattr(mirror, "get", get)
    monkeypatch.setattr(mirror, "TILE", 256)  # 2.56 km tiles, so a polygon spans two
    assert mirror.main([str(tmp_path / "evc")]) == 0
    out = tmp_path / "evc"
    record = json.loads((out / f"{mirror.NAME}.json").read_text(encoding="utf-8"))
    assert record["polygons"] == 3 and record["burnt"] == 2 and record["evcs"] == 2 and record["polygons_checked"] > 0
    assert not (out / "work").exists()
    table = evc.read_table(out / f"{mirror.NAME}.csv")
    assert table[1001].group == "Sub-alpine Grasslands, Shrublands or Woodlands" and set(table) == {43, 1001}
    with rasterio.open(out / f"{mirror.NAME}.tif") as src:
        assert src.crs.to_epsg() == evc.EPSG and src.res == (10.0, 10.0) and src.nodata == evc.NO_DATA
        assert src.tags(ns="IMAGE_STRUCTURE").get("LAYOUT") == "COG"
        got = [v[0] for v in src.sample([(x0 + 800, y0 - 1000), (x0 + 3500, y0 - 1000), (x0 + 5050, y0 - 550),
                                          (x0 + 7000, y0 - 3000)])]
    assert got == [1001, 43, 0, 0]  # the EVC-0 sliver isn't burnt


def test_the_evc_mirror_refuses_a_layer_that_changed_while_paging(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "mirror_evc", Path(__file__).resolve().parents[1] / "scripts" / "mirror_evc.py")
    mirror = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mirror)
    monkeypatch.setattr(mirror, "VICTORIA_LONLAT", (146.0, -37.05, 146.08, -37.0))
    monkeypatch.setattr(mirror, "PAGE", 2)
    transform, _, _ = mirror.grid()
    poly = shapely.box(transform.c + 100, transform.f - 500, transform.c + 400, transform.f - 100)
    # The service says three polygons but serves the same one twice and then one more.
    pages = {0: [_feature(1, 43, "Sub-alpine Woodland", "Sub-alpine Grasslands, Shrublands or Woodlands", poly)] * 2,
             2: [_feature(2, 43, "Sub-alpine Woodland", "Sub-alpine Grasslands, Shrublands or Woodlands", poly)]}

    def get(params, tries=6):
        if params.get("resultType") == "hits":
            return b'<wfs:FeatureCollection numberMatched="3" numberReturned="0"/>'
        return json.dumps({"features": pages[int(params["startIndex"])]}).encode()

    monkeypatch.setattr(mirror, "get", get)
    with pytest.raises(SystemExit, match="2 distinct polygons"):
        mirror.main([str(tmp_path / "evc")])
    # The pages are kept for a rerun; nothing half-written is left where a build would read it.
    assert len(list((tmp_path / "evc" / "work" / "pages").glob("*.json.gz"))) == 2
    assert not (tmp_path / "evc" / f"{mirror.NAME}.tif").exists()
    assert gzip.decompress((tmp_path / "evc" / "work" / "pages" / "00000000.json.gz").read_bytes())
