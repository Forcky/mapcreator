"""The mainland's ground classes from the state maps (MAINLAND_GRASS phase 2): NSW's SVTM, Victoria's EVCs and
Queensland's Regional Ecosystems ahead of NVIS, with NVIS where they say nothing or aren't mirrored."""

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
from mapcreator.core.grass import (ALPINE, BARE, BARE_RED, CHENOPOD, CHENOPOD_W, CROP, FOREST, HEATH, HUMMOCK,
                                   HUMMOCK_W, MULGA, PASTURE, SALT, SCRUB_RED, TUSSOCK, WET, WOODLAND)
from mapcreator.core.landcover import CLEARED
from mapcreator.providers.dcceew import nvis
from mapcreator.providers.nsw import svtm
from mapcreator.providers.qld import regional_ecosystems as qre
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


# -- Queensland's Regional Ecosystems: broad vegetation groups and the REDD's words -> ground classes ------------------

def test_every_broad_vegetation_group_number_has_a_class():
    # The remnant map's dominant BVGs (1:1M) run 1a to 35b (98 groups); each number has a class.
    assert set(landcover.QLD_BVG_GROUP) == set(range(1, 36)) and "" not in landcover.QLD_BVG_GROUP.values()


@pytest.mark.parametrize("bvg,key", [
    ("1a", FOREST), ("2a", FOREST), ("6a", FOREST), ("7a", FOREST), ("8a", FOREST),  # rainforest, wet tall forest
    ("9h", WOODLAND), ("11a", WOODLAND), ("13d", WOODLAND), ("16a", WOODLAND), ("16d", BARE),
    ("19a", HUMMOCK_W), ("20a", FOREST), ("21a", WOODLAND), ("21b", HEATH), ("22a", FOREST),
    ("23a", MULGA), ("24a", FOREST), ("24b", HEATH), ("25a", FOREST), ("26a", MULGA), ("27a", WOODLAND),
    ("28a", HEATH), ("28b", FOREST), ("28d", BARE), ("29a", HEATH), ("29b", HEATH), ("30a", TUSSOCK),
    ("31a", TUSSOCK), ("32a", TUSSOCK), ("33a", HUMMOCK), ("34c", WET), ("35a", FOREST), ("35b", SALT),
])
def test_a_broad_vegetation_group_gives_the_class_when_the_re_says_nothing_more(bvg, key):
    assert landcover.qld_re_class("1.1.1", bvg) == key


@pytest.mark.parametrize("re1,bvg,description,structure,wetland,key", [
    # Cunninghams Gap (the Cunningham Highway): heath and rock pavement on the rhyolite, the fern thicket above it,
    # wet tall forest, grassy open forest on basalt, and a community with its own words.
    ("12.8.19", "29b", "Heath and rock pavement with scattered shrubs or open woodland on Cainozoic igneous hills and "
     "mountains", "Open Shrubland", "Not a Wetland", HEATH),
    ("12.8.7", "6a", "Simple microphyll fern thicket with Acmena smithii on Cainozoic igneous rocks", "Closed Forest",
     "Not a Wetland", FOREST),
    ("12.8.9", "8a", "Lophostemon confertus open forest on Cainozoic igneous rocks", "Tall Open Forest",
     "Not a Wetland", FOREST),
    ("12.8.14", "11a", "Eucalyptus eugenioides, E. biturbinata, E. melliodora +/- E. tereticornis, Corymbia "
     "intermedia open forest on Cainozoic igneous rocks", "Open Forest", "Not a Wetland", WOODLAND),
    ("12.8.14b", "11a", "Eucalyptus quadrangulata, E. eugenioides +/- E. biturbinata tall open forest. Commonly has a "
     "moist ground layer dominated by ferns e.g. Blechnum neohollandicum.", "", "Not a Wetland", FOREST),
    ("12.8.20", "9h", "Shrubby woodland with Eucalyptus racemosa subsp. racemosa or E. dura on Cainozoic igneous rocks",
     "Woodland", "Not a Wetland", FOREST),
    # A woodland that names vine thicket in passing stays woodland; one that leads with it is forest.
    ("11.12.7", "13c", "Eucalyptus crebra woodland with patches of semi-evergreen vine thicket on igneous rocks",
     "Woodland", "Not a Wetland", WOODLAND),
    ("2.2.3", "28a", "Semi-deciduous microphyll vine thicket on coastal dunes", "Low Woodland", "Not a Wetland",
     FOREST),
    # Heathy woodland is heath, as Victoria's "Heathy Woodland".
    ("12.5.12", "9g", "Eucalyptus racemosa subsp. racemosa, E. latisinensis +/- Corymbia gummifera woodland with a "
     "heathy understorey", "Woodland", "Not a Wetland", HEATH),
    # Spinifex: hummock grassland, and woodland over it.
    ("1.11.12", "19a", "Triodia pungens hummock grassland (north)", "Hummock Grassland", "Not a Wetland", HUMMOCK),
    ("5.5.6a", "33b", "Corymbia terminalis low open woodland over Triodia pungens open hummock grassland", "",
     "Not a Wetland", HUMMOCK_W),
    # Chenopods lead, or sit under the trees; named after a grassland's own species, they don't.
    ("5.9.5", "31b", "Atriplex spp. and/or Sclerolaena spp. and/or Salsola australis open herbland on Cretaceous "
     "sediments", "Open Herbland", "Not a Wetland", CHENOPOD),
    ("5.3.8a", "16a", "Eucalyptus coolabah low open woodland with a distinct and semi-continuous, low shrub layer of "
     "Chenopodium auricomum", "", "Riverine", CHENOPOD_W),
    ("4.3.16a", "30a", "Astrebla elymoides tussock grassland, commonly with Astrebla spp., Eulalia aurea, occasionally "
     "with Chenopodium auricomum", "", "Not a Wetland", TUSSOCK),
    # Wetland, grassland and shrubland among woodland groups; samphire and mud flats in the saltpans' group.
    ("3.3.64", "22b", "Baloskion tetraphyllum and/or Leptocarpus spp. sedgeland", "Open Sedgeland", "Palustrine", WET),
    ("10.3.7", "16a", "Astrebla squarrosa and Brachyachne convergens grassland on alluvium", "Tussock Grassland",
     "Not a Wetland", TUSSOCK),
    ("11.9.11", "25a", "Acacia harpophylla shrubland on fine-grained sedimentary rocks", "Tall Shrubland",
     "Not a Wetland", HEATH),
    ("11.1.2a", "35b", "Bare mud flats on Quaternary estuarine deposits, with very isolated individual stunted "
     "mangroves", "", "Intertidal", SALT),
    ("8.1.1", "35b", "Mangrove closed forest to open shrubland of marine clay plains and estuaries", "Closed Forest",
     "Intertidal", FOREST),
    ("8.1.2", "35b", "Samphire open forbland on saltpans and plains adjacent to mangroves", "Open Forbland",
     "Intertidal", SALT),
    # River channels stay bare, though they name waterholes; rock pavements are bare.
    ("12.3.7b", "16d", "Naturally occurring instream waterholes and lagoons, both permanent and intermittent", "",
     "Riverine", BARE),
    ("3.12.34", "29b", "Igneous rock pavements associated with mountains and some offshore islands", "Bare",
     "Not a Wetland", BARE),
])
def test_the_dominant_res_words_refine_its_group(re1, bvg, description, structure, wetland, key):
    assert landcover.qld_re_class(re1, bvg, description, structure, wetland) == key


@pytest.mark.parametrize("re1,bvg,key", [
    ("non-remnant", "non-remnant", ""), ("plantation", "plantation", ""), ("water", "water", ""),
    ("ocean", "water", ""), ("estuary", "water", ""), ("sand", "water", BARE), ("", "", ""),
    ("1.1.1", "", ""), ("1.1.1", "99z", ""),
])
def test_non_remnant_land_plantations_water_and_the_unknown_leave_the_point_to_clum_and_nvis(re1, bvg, key):
    assert landcover.qld_re_class(re1, bvg) == key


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


def _ground(epsg, centre, settings, caplog, height=400.0):
    line = np.column_stack([centre[0] + np.linspace(-800, 800, 17), np.full(17, centre[1])])
    with caplog.at_level(logging.WARNING):
        return regions._mainland_grass(epsg)(line, 300.0, settings, elevation=lambda x, y: np.full(len(x), height))


def _xy(centre, *dx):
    return np.column_stack([centre[0] + np.array(dx, dtype=float), np.full(len(dx), centre[1])])


@pytest.mark.parametrize("town,lon,lat,state", [
    ("Melbourne", 144.96, -37.81, "VICTORIA"), ("Mt Hotham", 147.15, -36.98, "VICTORIA"),
    ("Mildura", 142.16, -34.21, "VICTORIA"), ("Wodonga", 146.89, -36.13, "VICTORIA"),
    ("Echuca", 144.75, -36.15, "VICTORIA"), ("Mallacoota", 149.75, -37.56, "VICTORIA"),
    ("Albury", 146.92, -36.07, "NSW"), ("Moama", 144.76, -36.11, "NSW"), ("Eden", 149.9, -37.07, "NSW"),
    ("Springwood", 150.57, -33.7, "NSW"), ("Canberra", 149.13, -35.28, "NSW"), ("Thredbo", 148.3, -36.5, "NSW"),
    ("Broken Hill", 141.47, -31.95, "NSW"), ("Tweed Heads", 153.54, -28.18, "NSW"), ("Mungindi", 148.98, -28.98, "NSW"),
    ("Brisbane", 153.03, -27.47, "QUEENSLAND"), ("Goondiwindi", 150.31, -28.55, "QUEENSLAND"),
    ("Warwick", 152.03, -28.21, "QUEENSLAND"), ("Cunninghams Gap", 152.39, -28.06, "QUEENSLAND"),
    ("Cairns", 145.77, -16.92, "QUEENSLAND"), ("Mt Isa", 139.49, -20.73, "QUEENSLAND"),
    ("Camooweal", 138.12, -19.92, "QUEENSLAND"), ("Birdsville", 139.35, -25.9, "QUEENSLAND"),
    ("Thursday Island", 142.22, -10.58, "QUEENSLAND"), ("Saibai", 142.62, -9.38, "QUEENSLAND"),
    ("Adelaide", 138.6, -34.93, None), ("Tennant Creek", 134.19, -19.65, None), ("Innamincka", 140.73, -27.74, None),
])
def test_the_state_outlines_put_towns_on_their_side_of_the_border(town, lon, lat, state):
    from mapcreator.regions import states

    found = {s for s in ("VICTORIA", "NSW", "QUEENSLAND") if states.may_be_in(getattr(states, s), [lon], [lat])}
    assert found == ({state} if state else set())


def test_the_queensland_outline_shares_the_nsw_border_without_overlapping_it():
    from mapcreator.regions import states

    assert states.QUEENSLAND.is_valid and states.QUEENSLAND.intersection(states.NSW).area == 0
    assert states.QUEENSLAND.touches(states.NSW)


def test_the_evc_reader_loads_the_corridor_and_names_each_evc(evc_mirror):
    path, centre, _ = evc_mirror
    source = evc.Evcs(str(path), MGA55)
    source.load_corridor(centre[None], 300.0)
    assert source.table[1001].name == "Alpine Grassland"
    assert source.evcs(*_xy(centre, -700, 0, 700, 50_000).T).tolist() == [1001, evc.NO_DATA, 43, evc.NO_DATA]


def test_victorias_evcs_give_alpine_and_woodland_and_nvis_the_rest(evc_mirror, tmp_path, no_network, caplog):
    path, centre, nv = evc_mirror
    settings = SimpleNamespace(nvis_source=str(nv), clum_source="", evc_source=str(path), cache_dir=tmp_path)
    gmap = _ground(MGA55, centre, settings, caplog, height=1750.0)
    # Alpine grassland, then nothing (NVIS's cleared land, which no land use says is farmed: alpine at 1,750 m), then
    # the snow gum woodland, which the height rule would have left alone too.
    assert gmap.classes(_xy(centre, -700, 0, 700)).tolist() == [ALPINE, ALPINE, WOODLAND]
    low = _ground(MGA55, centre, settings, caplog)
    assert low.classes(_xy(centre, -700, 0, 700)).tolist() == [ALPINE, PASTURE, WOODLAND]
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


# -- Queensland's Regional Ecosystems: the reader and the region -----------------------------------------------------

MGA56 = 28356
GAP_LONLAT = (152.3954, -28.0601)  # Cunninghams Gap, in the polygon of re "12.8.19/12.8.7"
QLD_ROWS = [  # id, re1, dbvg1m, description, structure, wetland
    (1, "12.8.19", "29b", "Heath and rock pavement with scattered shrubs or open woodland on Cainozoic igneous hills "
     "and mountains", "Open Shrubland", "Not a Wetland"),
    (2, "non-remnant", "non-remnant", "", "", ""),
    (3, "12.8.9", "8a", "Lophostemon confertus open forest on Cainozoic igneous rocks", "Tall Open Forest",
     "Not a Wetland"),
]


def _qld_mirror(folder, centre, epsg, cells):
    """A 2 km square RE grid (10 m, EPSG:3577) round `centre` (in `epsg`), with QLD_ROWS as its table."""
    ex, ny = Transformer.from_crs(epsg, qre.EPSG, always_xy=True).transform(*centre)
    path = folder / "qld_re.tif"
    with rasterio.open(path, "w", driver="GTiff", width=200, height=200, count=1, dtype="uint16",
                       crs=f"EPSG:{qre.EPSG}", nodata=qre.NO_DATA, transform=from_origin(ex - 1000, ny + 1000, 10, 10),
                       tiled=True, blockxsize=128, blockysize=128) as dst:
        dst.write(cells.astype(np.uint16), 1)
    with open(folder / "qld_re.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "re1", "dbvg1m", "description", "structure", "wetland", "bvg_description"])
        for row in QLD_ROWS:
            w.writerow([*row, ""])
    return path


@pytest.fixture
def qld_mirror(tmp_path):
    """An RE grid round Cunninghams Gap (MGA56): heath (12.8.19) to the west, non-remnant land in the middle, wet tall
    forest (12.8.9) to the east; NVIS all cleared."""
    centre = np.array(Transformer.from_crs(7844, MGA56, always_xy=True).transform(*GAP_LONLAT))
    cells = np.full((200, 200), 2)
    cells[:, :80] = 1
    cells[:, 120:] = 3
    return _qld_mirror(tmp_path, centre, MGA56, cells), centre, _nvis(tmp_path, centre, MGA56)


def test_the_qld_re_reader_loads_the_corridor_and_names_each_pair(qld_mirror):
    path, centre, _ = qld_mirror
    source = qre.RegionalEcosystems(str(path), MGA56)
    source.load_corridor(centre[None], 300.0)
    assert source.table[1] == qre.RegionalEcosystem("12.8.19", "29b", QLD_ROWS[0][3], "Open Shrubland", "Not a Wetland")
    assert source.numbers(*_xy(centre, -700, 0, 700, 50_000).T).tolist() == [1, 2, 3, qre.NO_DATA]


def test_queenslands_res_give_heath_and_forest_and_nvis_the_non_remnant_land(qld_mirror, tmp_path, no_network,
                                                                            caplog):
    path, centre, nv = qld_mirror
    settings = SimpleNamespace(nvis_source=str(nv), clum_source="", qld_re_source=str(path), cache_dir=tmp_path)
    gmap = _ground(MGA56, centre, settings, caplog)
    # Heath on the rhyolite, non-remnant land left to NVIS (cleared: pasture), then the wet tall forest.
    assert gmap.classes(_xy(centre, -700, 0, 700)).tolist() == [HEATH, PASTURE, FOREST]
    assert qre.ATTRIBUTION in gmap.attributions and gmap.notes == ("CLUM not configured",)
    assert "Queensland RE" not in caplog.text


def test_queenslands_non_remnant_land_takes_clums_land_use(qld_mirror, tmp_path, no_network, caplog, monkeypatch):
    from mapcreator.providers.abares import clum as clum_mod

    class _Clum:  # cropping everywhere
        def __init__(self, *a, **k):
            pass

        def load_corridor(self, *a, **k):
            pass

        def codes(self, x, y):
            return np.full(len(x), 331)

    monkeypatch.setattr(clum_mod, "Clum", _Clum)
    path, centre, nv = qld_mirror
    settings = SimpleNamespace(nvis_source=str(nv), clum_source="clum.tif", qld_re_source=str(path),
                               cache_dir=tmp_path)
    gmap = _ground(MGA56, centre, settings, caplog)
    # Cropping doesn't overrule the REs' native classes; on the non-remnant land it's crop.
    assert gmap.classes(_xy(centre, -700, 0, 700)).tolist() == [HEATH, CROP, FOREST]


def test_without_the_qld_re_mirror_queensland_is_nvis_with_a_warning(qld_mirror, tmp_path, no_network, caplog):
    path, centre, nv = qld_mirror
    for source, note in (("", "Queensland RE not configured"),
                         (str(tmp_path / "missing.tif"), "Queensland RE unavailable")):
        caplog.clear()
        settings = SimpleNamespace(nvis_source=str(nv), clum_source="", qld_re_source=source, cache_dir=tmp_path)
        gmap = _ground(MGA56, centre, settings, caplog)
        assert gmap.notes == ("CLUM not configured", note) and qre.ATTRIBUTION not in gmap.attributions
        assert gmap.classes(_xy(centre, -700, 700)).tolist() == [PASTURE, PASTURE]
        assert any("Queensland RE" in r.getMessage() and "from NVIS" in r.getMessage() for r in caplog.records)


def test_no_queensland_warning_for_a_road_nowhere_near_it(evc_mirror, tmp_path, no_network, caplog):
    path, centre, nv = evc_mirror
    settings = SimpleNamespace(nvis_source=str(nv), clum_source="", evc_source=str(path), qld_re_source="",
                               cache_dir=tmp_path)
    gmap = _ground(MGA55, centre, settings, caplog)
    assert gmap.notes == ("CLUM not configured",) and "Queensland" not in caplog.text


@pytest.fixture
def border_mirrors(tmp_path):
    """The NSW-Queensland border near Wallangarra (MGA56), drawn as a north-south line through the centre: the SVTM
    has heath (PCT 1083) to the west and no data to the east; the RE map has nothing to the west and wet tall forest
    (12.8.9) to the east; NVIS all cleared."""
    centre = np.array(Transformer.from_crs(7844, MGA56, always_xy=True).transform(151.93, -28.92))
    ex, ny = Transformer.from_crs(MGA56, svtm.EPSG, always_xy=True).transform(*centre)
    cells = np.full((400, 400), svtm.NO_DATA, dtype=np.uint16)
    cells[:, :200] = 1083
    nsw = tmp_path / "nsw"
    nsw.mkdir()
    with rasterio.open(nsw / "svtm.tif", "w", driver="GTiff", width=400, height=400, count=1, dtype="uint16",
                       crs="EPSG:3308", nodata=svtm.NO_DATA, transform=from_origin(ex - 1000, ny + 1000, 5, 5)) as dst:
        dst.write(cells, 1)
    with open(nsw / "svtm.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["PCTID", "PCTName", "vegClass", "vegForm"])
        w.writerow([1083, "Blue Mountains Heath", "Sydney Montane Heaths", "Heathlands"])
    qld = tmp_path / "qld"
    qld.mkdir()
    cells = np.zeros((200, 200))
    cells[:, 100:] = 3
    return nsw / "svtm.tif", _qld_mirror(qld, centre, MGA56, cells), centre, _nvis(tmp_path, centre, MGA56)


def test_along_the_nsw_queensland_border_each_state_classes_and_is_credited_for_its_own_side(border_mirrors, tmp_path,
                                                                                             no_network, caplog):
    nsw, qld, centre, nv = border_mirrors
    settings = SimpleNamespace(nvis_source=str(nv), clum_source="", svtm_source=str(nsw), qld_re_source=str(qld),
                               cache_dir=tmp_path)
    gmap = _ground(MGA56, centre, settings, caplog)
    assert gmap.classes(_xy(centre, -600, -300, 300, 600)).tolist() == [HEATH, HEATH, FOREST, FOREST]
    assert svtm.ATTRIBUTION in gmap.attributions and qre.ATTRIBUTION in gmap.attributions
    assert gmap.notes == ("CLUM not configured",)
    # A road on the NSW side only: the RE map's blocks reach it, but it classes none of its ground.
    line = np.column_stack([centre[0] + np.linspace(-900, -500, 5), np.full(5, centre[1])])
    gmap = regions._mainland_grass(MGA56)(line, 50.0, settings)
    assert gmap.classes(_xy(centre, -900, -700, -500)).tolist() == [HEATH] * 3
    assert svtm.ATTRIBUTION in gmap.attributions and qre.ATTRIBUTION not in gmap.attributions


def test_queenslands_res_are_credited_in_attribution_txt_through_the_mesh_stage(qld_mirror, tmp_path, no_network,
                                                                               caplog):
    from dataclasses import asdict

    from mapcreator.pipeline import mesh_stage, track_stage
    from mapcreator.pipeline.workdir import WorkDir
    from mapcreator.providers.base import Attribution

    path, centre, nv = qld_mirror
    settings = SimpleNamespace(nvis_source=str(nv), clum_source="", qld_re_source=str(path), cache_dir=tmp_path)
    gmap = _ground(MGA56, centre, settings, caplog)
    gmap.materials(_xy(centre, -700, 0, 700), np.full(3, 10.0))  # as the mesh stage does, before it credits
    work = WorkDir(tmp_path / "work")
    work.write_json(mesh_stage.STAGE, "attributions.json", [asdict(a) for a in gmap.attributions])
    credited = track_stage._attributions(SimpleNamespace(attributions=()), work)
    assert qre.ATTRIBUTION in credited and all(isinstance(a, Attribution) for a in credited)
    line = qre.ATTRIBUTION.line()
    assert "CC BY 4.0" in line and "© The State of Queensland" in line and "Regional Ecosystem Description" in line
    assert qre.ATTRIBUTION.redistributable


# -- The Queensland RE mirror script, against a stand-in MapServer and REDD ------------------------------------------

def _mirror_qld():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "mirror_qld_re", Path(__file__).resolve().parents[1] / "scripts" / "mirror_qld_re.py")
    mirror = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mirror)
    return mirror


def _xlsx(rows: list[list[str]]) -> bytes:
    """A one-sheet workbook as Excel writes it: the headings as shared strings, the rest inline."""
    import io
    import zipfile
    from xml.sax.saxutils import escape

    def col(i):
        return "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[i]

    head = rows[0]
    sst = "".join(f"<si><t>{escape(v)}</t></si>" for v in head)
    body = ['<row r="1">' + "".join(f'<c r="{col(i)}1" t="s"><v>{i}</v></c>' for i in range(len(head))) + "</row>"]
    for n, row in enumerate(rows[1:], 2):
        cells = "".join(f'<c r="{col(i)}{n}" t="inlineStr"><is><t>{escape(v)}</t></is></c>'
                        for i, v in enumerate(row) if v != "")
        body.append(f'<row r="{n}">{cells}</row>')
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("xl/sharedStrings.xml", f"<sst {ns}>{sst}</sst>")
        z.writestr("xl/worksheets/sheet1.xml", f"<worksheet {ns}><sheetData>{''.join(body)}</sheetData></worksheet>")
    return out.getvalue()


REDD_HEAD = ["SORT_ORDER", "NAME", "DEFUNCT", "DESCRIPTION", "SHORT_DESCRIPTION", "WETLAND_SYSTEM", "STRUCTURE_CODE",
             "BVG1M"]
REDD_ROWS = [
    ["1483", "12.8.19", "Active", "Heath and rock pavement with scattered shrubs or open woodland. Not a Wetland. "
     "(BVG1M: 29b).", "Heath and rock pavement with scattered shrubs or open woodland on Cainozoic igneous hills and "
     "mountains", "Not a Wetland", "Open Shrubland", "29b"],
    ["1478", "12.8.14", "Active", "Eucalyptus eugenioides open forest. Occurs on Cainozoic igneous rocks. Not a "
     "Wetland. (BVG1M: 11a).\n\nVegetation communities in this regional ecosystem include:\n12.8.14a: Eucalyptus "
     "moluccana open forest +/- E. tereticornis. Understorey generally sparse. Occurs on Cainozoic igneous rocks. Not "
     "a Wetland. (BVG1M: 13d).\n12.8.14x1: [RE not in use]†: This regional ecosystem is now mapped as "
     "12.9-10.5d. Woodland of Eucalyptus eugenioides. Occurs on sediments. Contains Palustrine. (BVG1M: 8a).",
     "Eucalyptus eugenioides open forest on Cainozoic igneous rocks", "Not a Wetland", "Open Forest", "11a"],
]


def test_the_redd_workbook_is_read_and_each_re_and_community_described():
    mirror = _mirror_qld()
    redd = mirror.redd_table(mirror.read_xlsx(_xlsx([REDD_HEAD, *REDD_ROWS])))
    assert set(redd) == {"12.8.19", "12.8.14"} and redd["12.8.19"]["BVG1M"] == "29b"
    assert mirror.community(redd, "12.8.19") == (REDD_ROWS[0][4], "Open Shrubland", "Not a Wetland")
    # A community: the first part of its own paragraph (to "Occurs"), no structure, its own wetland system.
    assert mirror.community(redd, "12.8.14a") == ("Eucalyptus moluccana open forest +/- E. tereticornis. Understorey "
                                                  "generally sparse.", "", "Not a Wetland")
    assert mirror.community(redd, "12.8.14x1") == ("This regional ecosystem is now mapped as 12.9-10.5d. Woodland of "
                                                   "Eucalyptus eugenioides.", "", "Contains Palustrine")
    # One the REDD doesn't describe takes its RE's words; a label or an unknown RE has none.
    assert mirror.community(redd, "12.8.14z") == (REDD_ROWS[1][4], "", "Not a Wetland")
    assert mirror.community(redd, "non-remnant") == ("", "", "") == mirror.community(redd, "99.9.9")


def test_the_redd_workbook_is_found_by_its_version_and_a_missing_one_stops_the_mirror():
    mirror = _mirror_qld()
    package = {"result": {"resources": [
        {"name": "Regional Ecosystem Description Database (Version 13.1)", "format": "XLSX", "url": "a.xlsx"},
        {"name": "Regional Ecosystem Description Database (Version 13.1)", "format": "PDF", "url": "a.pdf"}]}}
    assert mirror.redd_url(package) == "a.xlsx"
    package["result"]["resources"].pop(0)
    with pytest.raises(SystemExit, match="no REDD workbook for version 13.1"):
        mirror.redd_url(package)


@pytest.mark.parametrize("re1,base", [("12.8.19", "12.8.19"), ("12.8.14a", "12.8.14"), ("2.2.1x1", "2.2.1"),
                                      ("12.9-10.17e", "12.9-10.17"), ("10.3.15ax1", "10.3.15"), ("non-remnant", ""),
                                      ("water", ""), ("", "")])
def test_a_communitys_re(re1, base):
    assert _mirror_qld().base_re(re1) == base


REDD_URL = "https://example.org/redd_v13_1.xlsx"


def _qld_feature(oid, re1, bvg, poly):
    return {"type": "Feature", "id": oid, "geometry": shapely.geometry.mapping(poly),
            "properties": {"objectid": oid, "re1": re1, "dbvg1m": bvg}}


def _stand_in_service(mirror, monkeypatch, features, ids=None):
    """The MapServer (ids, batches of GeoJSON, the BVG table) and the REDD download, without the network."""
    by_id = {f["properties"]["objectid"]: f for f in features}
    calls = []

    def query(table, params):
        calls.append((table, params))
        if table == qre.BVG_TABLE:
            return {"features": [{"attributes": {"dbvg1m": "29b", "bvg_description": "Open shrublands to open heaths"}},
                                 {"attributes": {"dbvg1m": "13d", "bvg_description": "Gum-topped box woodlands"}}]}
        assert params["returnIdsOnly"] == "true"
        return {"objectIds": list(reversed(ids if ids is not None else list(by_id)))}

    def fetch(url, data=None, tries=6):
        calls.append((url, data))
        if url == qre.REDD_API:
            return json.dumps({"result": {"resources": [
                {"name": "Regional Ecosystem Description Database (Version 13.0)", "format": "XLSX", "url": "old"},
                {"name": "Regional Ecosystem Description Database (Version 13.1)", "format": "XLSX",
                 "url": REDD_URL}]}}).encode()
        if url == REDD_URL:
            return _xlsx([REDD_HEAD, *REDD_ROWS])
        assert url.endswith(f"/{qre.LAYER}/query") and data["outSR"] == "3577" and data["f"] == "geojson"
        wanted = [int(v) for v in data["objectIds"].split(",")]
        return json.dumps({"type": "FeatureCollection", "features": [by_id[i] for i in wanted if i in by_id]}).encode()

    monkeypatch.setattr(mirror, "query", query)
    monkeypatch.setattr(mirror, "fetch", fetch)
    return calls


def test_the_qld_re_mirror_pages_buckets_burns_joins_and_checks(tmp_path, monkeypatch):
    mirror = _mirror_qld()
    monkeypatch.setattr(mirror, "BATCH", 2)
    monkeypatch.setattr(mirror, "TILE", 128)  # 1.28 km tiles, so a polygon spans several
    monkeypatch.setattr(mirror, "FLUSH_BYTES", 100)  # flush the tiles' records often
    bbox = (152.38, -28.07, 152.41, -28.05)
    transform, width, height = mirror.grid(bbox)
    gx, gy = Transformer.from_crs(4283, qre.EPSG, always_xy=True).transform(*GAP_LONLAT)
    x0, y0 = transform.c, transform.f
    features = [
        _qld_feature(11, "12.8.19", "29b", shapely.box(gx - 400, gy - 300, gx + 400, gy + 300)),
        _qld_feature(12, "12.8.14a", "13d", shapely.box(x0 + 50, y0 - 900, x0 + 1400, y0 - 50)),
        _qld_feature(13, "non-remnant", "non-remnant", shapely.box(x0 - 5000, y0 - 2000, x0 + 600, y0 - 1000)),
        _qld_feature(14, "12.8.19", "29b", shapely.box(x0 + 1500, y0 - 400, x0 + 1700, y0 - 50)),
        _qld_feature(15, "", "", shapely.box(x0 + 2000, y0 - 400, x0 + 2100, y0 - 300)),  # no RE: not burnt
    ]
    calls = _stand_in_service(mirror, monkeypatch, features)
    out = tmp_path / "qld_re"
    assert mirror.main([str(out), "--bbox", *map(str, bbox)]) == 0
    # The ids inside the box first, then batches of two in id order (fetched by a pool, so in any order).
    assert calls[0][0] == qre.LAYER and calls[0][1]["geometry"] == ",".join(map(str, bbox))
    assert sorted(c[1]["objectIds"] for c in calls[1:] if isinstance(c[0], str) and c[0] not in (qre.REDD_API, REDD_URL)) == \
        ["11,12", "13,14", "15"]
    record = json.loads((out / f"{mirror.NAME}.json").read_text(encoding="utf-8"))
    assert record["polygons"] == 5 and record["burnt"] == 4 and record["pairs"] == 3 and record["pairs_described"] == 2
    assert record["cunninghams_gap"] is True and record["polygons_checked"] > 0 and record["bbox"] == list(bbox)
    assert record["epsg"] == 3577 and record["licence"] == "CC BY 4.0" and not (out / "work").exists()
    assert record["redd"] == REDD_URL
    table = qre.read_table(out / f"{mirror.NAME}.csv")
    assert {(r.re1, r.bvg) for r in table.values()} == {("12.8.19", "29b"), ("12.8.14a", "13d"),
                                                        ("non-remnant", "non-remnant")}
    number = {r.re1: n for n, r in table.items()}
    assert table[number["12.8.14a"]].description.startswith("Eucalyptus moluccana open forest")
    with open(out / f"{mirror.NAME}.csv", encoding="utf-8", newline="") as f:
        assert {r["dbvg1m"]: r["bvg_description"] for r in csv.DictReader(f)}["29b"] == "Open shrublands to open heaths"
    with rasterio.open(out / f"{mirror.NAME}.tif") as src:
        assert src.crs.to_epsg() == qre.EPSG and src.res == (10.0, 10.0) and src.nodata == qre.NO_DATA
        assert src.tags(ns="IMAGE_STRUCTURE").get("LAYOUT") == "COG"
        got = [int(v[0]) for v in src.sample([(gx, gy), (x0 + 700, y0 - 500), (x0 + 300, y0 - 1500),
                                              (x0 + 2050, y0 - 350), (x0 + 30, y0 - height * 10 + 30)])]
    # The heath, the community, the non-remnant polygon cut to the grid, the polygon with no RE, and open ground.
    assert got == [number["12.8.19"], number["12.8.14a"], number["non-remnant"], 0, 0]


def test_the_qld_re_mirror_refuses_a_batch_the_service_cant_fill(tmp_path, monkeypatch):
    mirror = _mirror_qld()
    monkeypatch.setattr(mirror, "BATCH", 2)
    bbox = (152.38, -28.07, 152.41, -28.05)
    transform, _, _ = mirror.grid(bbox)
    poly = shapely.box(transform.c + 100, transform.f - 500, transform.c + 400, transform.f - 100)
    # The ids list three polygons, but the service has lost the third by the time it's asked for.
    _stand_in_service(mirror, monkeypatch, [_qld_feature(1, "12.8.19", "29b", poly),
                                            _qld_feature(2, "12.8.19", "29b", poly)], ids=[1, 2, 3])
    with pytest.raises(SystemExit, match="asked for 1 polygons, got 0"):
        mirror.main([str(tmp_path / "qld_re"), "--bbox", *map(str, bbox)])
    # The batch that came is kept for a rerun; nothing half-written is left where a build would read it.
    assert len(list((tmp_path / "qld_re" / "work" / "pages").glob("*.json.gz"))) == 1
    assert not (tmp_path / "qld_re" / f"{mirror.NAME}.tif").exists()


def test_the_whole_state_mirror_refuses_a_polygon_outside_its_grid(tmp_path, monkeypatch):
    mirror = _mirror_qld()
    monkeypatch.setattr(mirror, "QUEENSLAND_LONLAT", (152.38, -28.07, 152.41, -28.05))  # a small "state"
    transform, _, _ = mirror.grid(mirror.QUEENSLAND_LONLAT)
    far = shapely.box(transform.c - 9000, transform.f - 500, transform.c + 400, transform.f - 100)
    _stand_in_service(mirror, monkeypatch, [_qld_feature(1, "12.8.19", "29b", far)])
    with pytest.raises(SystemExit, match="outside the grid"):
        mirror.main([str(tmp_path / "qld_re")])
