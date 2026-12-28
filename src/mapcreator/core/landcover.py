"""The mainland's ground classes (`core.grass`) from national rasters: NVIS 7.0's vegetation subgroups for the class,
ABARES' land use (CLUM) on cleared land, ESA WorldCover at 10 m, and the DEM.

Tasmania's classes come from TASVEG's polygons (`grass.GroundMap`). Outside Tasmania there's no map that good, so a
class is worked out per point from what each raster says there, by these rules, in order (`classify`):

1. **NVIS subgroup -> class** (`NVIS_CLASS`): 85 subgroups onto Tasmania's classes and the mainland's own
   (spinifex, saltbush, red scrub, mulga, salt, heath).
2. **The look.** A track is arid when the arid-only classes (`ARID_ONLY`) are at least ARID_SHARE of the native
   vegetation in NVIS cells within REGION_M of its road (`arid_share`); then forest, woodland, heath, bare ground
   and pasture take their red-ground forms (`ARID_FORMS`). The test is regional on purpose: a cleared, pastoral
   corridor in the Flinders Ranges is still semi-arid country. But red ground needs a dry or a tropical climate, and in a
   `temperate` one those classes take the forms they have without it (`TEMPERATE_FORMS`): NVIS also puts coastal mallee
   and lagoons among them, and round Budgewoi (NSW), Kingscote and Esperance (Dec 2026) that made the ground a red
   desert's. In the tropical north a savanna track (`savanna_cover`,
   judged on the same region, ahead of the arid test) has its own forms (`SAVANNA_FORMS`). Bush doesn't tell every dry
   place: Longreach's is Mitchell grass and Southern Cross's gum woodland, as in wetter country. So any other track is
   temperate, its grass as dry as it is there in midsummer (`providers.silo.dry_country`): green, fading, or straw, whose
   paddocks are dry pasture and whose verge is cured (`grass.cured`).
3. **Land use** (CLUM, ALUM v8 codes; `land_use`): plantations are forest (or red scrub in the arid look)
   wherever they are. On NVIS's cleared, regrowth or unknown cells, cropping is crop; pasture, horticulture, land in
   transition, farm infrastructure, rural residential and utilities are pasture; urban residential is pasture (watered,
   so never dry pasture in the temperate looks), or grassy woodland where WorldCover sees trees (the Dandenong Ranges'
   villages). Transport (570-579) and services and
   recreation (550-559) are ignored: CLUM maps road reserves at 50 m, a tenth to a quarter of a 250 m corridor, and
   a ski resort as recreation; neither says what's on the ground.
4. **NVIS "cleared" under bush:** where NVIS says cleared, WorldCover sees trees and CLUM says conservation or
   native forest (110-229), it's forest: a road reserve generalised into a 100 m cell. Where CLUM has no word on it (a
   road, a reserve for recreation, or no CLUM) it's grassy woodland, not a lawn under the trees.
5. **WorldCover at 10 m:** grassland or cropland inside a woody class where CLUM says pasture or crop is a paddock;
   any other grassland in a forest is a clearing, with grassy woodland's ground: the scenery stage stands no trees
   there, and a forest's bare floor lay in the open sun;
   bare is bare ground, but for a crop's paddock and a dry climate's cleared land; a salt lake is bush where it has
   trees, and wetland (saltbush in the arid look) where it has grass or shrubs; herbaceous wetland is wetland; built-up
   is pasture; water is bare (the water mesh covers it).
   Trees in an open class leave it alone: trees come from the scenery stage.
6. **Gaps** are pasture, as in Tasmania.
7. **Alpine:** tussock, wetland, heath, bare ground and cleared land that isn't farmed or a town at or above
   ALPINE_FROM_M, and WorldCover's moss and lichen up there, are alpine.

**State maps** (phase 2), where a state's own map is finer than NVIS, take NVIS's place in step 1 wherever they
class a point (`classify`'s `state`): NSW's State Vegetation Type Map (5 m Plant Community Types, by formation and
vegetation class: `svtm_class`), Victoria's Ecological Vegetation Classes (10 m, by EVC and EVC group:
`evc_class`) and Queensland's Regional Ecosystems (10 m from 1:100,000 polygons whose positional accuracy is 100 m,
by each polygon's dominant broad vegetation group, refined by its dominant RE's words in the REDD: `qld_re_class`).
The SVTM also says where land isn't native vegetation ("Not classified", CLEARED), which then counts as NVIS's
cleared land in steps 3 and 4. Victoria's map has no such class (it leaves out cleared, non-native and bare ground),
so where it has no EVC, NVIS decides; Queensland's maps cleared land as "non-remnant" (which may be regrowth), and
there, on plantations and on water, NVIS decides too. NSW's and Victoria's maps name alpine vegetation outright, so
step 7's height rule is only for points the state maps don't class (Queensland's few peaks over 1,300 m are
rainforest and heath, which its map names); their alpine ground stays alpine where WorldCover sees bare rock. The
look (step 2) is still NVIS's, judged on the region round the road.

Without CLUM (no mirror), steps 3 and 4 are skipped and the classes come from NVIS and WorldCover alone: cleared
land is all pasture. NVIS's cells are 100 m and dominant-type only, so WorldCover and CLUM do the fine work near
the road. MAINLAND_GRASS research (28 Nov 2026) measured these rules on seven roads.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from mapcreator.core import grass, savanna
from mapcreator.core.grass import (ALPINE, BARE, BARE_RED, CHENOPOD, CHENOPOD_W, CROP, FOREST, HEATH, HUMMOCK,
                                   HUMMOCK_W, MULGA, PASTURE, PASTURE_DRY, ROUGH, SALT, SAVANNA, SCRUB_RED, TUSSOCK, UNKNOWN,
                                   WET, WOODLAND)

WATER = "water"  # NVIS 46 and WorldCover's water: drawn as bare ground under the water mesh

# NVIS 7.0 Major Vegetation Subgroups (extant) by class. 99 (unknown/no data) and anything not named is UNKNOWN.
_NVIS = {
    # Rainforest, wet and dry sclerophyll forest with a shrubby understorey, Callitris, brigalow, other Acacia,
    # Melaleuca and Casuarina forest, low closed forest, mangroves, Leptospermum, tall open forest with ferns.
    FOREST: (1, 2, 3, 4, 6, 8, 11, 12, 13, 14, 15, 16, 26, 28, 40, 47, 53, 54, 58, 60, 62, 74, 75),
    # Open forest and woodland with a grassy or tussock understorey; 59: woodland with herbs, sedges or wet tussock
    # (snow gum at Hotham); 7: tropical savanna (`SAVANNA` in the savanna look); 97: unclassified native.
    WOODLAND: (5, 7, 9, 19, 48, 59, 70, 71, 79, 97),
    TUSSOCK: (34, 35, 36, 37, 64),  # Mitchell grass, blue grass, temperate and other tussock, other grasslands
    WET: (38, 41, 44, 57, 63),  # wet tussock, saline sedgeland, freshwater and aquatic, lignum, sedgelands
    # Heath, Melaleuca shrubland, banksia woodland, sparse shrubland, other shrubland, Acacia shrubland: heath in the
    # temperate look, mulga's red ground in the arid one.
    HEATH: (30, 49, 50, 80, 32, 21, 25),
    HUMMOCK: (33,),  # hummock grassland: spinifex
    HUMMOCK_W: (10, 18, 23, 27, 51, 52, 66, 72),  # each "... with hummock grass"
    CHENOPOD: (31, 39, 93),  # saltbush and bluebush, mixed chenopod and samphire, modified chenopod
    CHENOPOD_W: (22, 56, 65, 73),  # each "... with chenopods"
    SCRUB_RED: (29, 55, 68, 69),  # mallee with a shrubby understorey
    MULGA: (20, 24, 45, 61, 67),  # mulga and Acacia with sparse tussock; mallee with tussock
    ROUGH: (90, 91, 92),  # regrowth
    BARE: (17, 42),  # rock and fjaeldmark, naturally bare
    SALT: (43,),  # salt lakes
    WATER: (46,),
    PASTURE: (98,),  # cleared, non-native vegetation, buildings
}
NVIS_CLASS = {v: k for k, vs in _NVIS.items() for v in vs}
_NVIS_LOOKUP = np.full(256, UNKNOWN, dtype=object)
for _v, _k in NVIS_CLASS.items():
    _NVIS_LOOKUP[_v] = _k

# The look (`grass.LOOKS`): arid where these are at least ARID_SHARE of the native vegetation within REGION_M.
ARID_ONLY = frozenset({HUMMOCK, HUMMOCK_W, CHENOPOD, CHENOPOD_W, SCRUB_RED, MULGA, SALT})
ARID_SHARE = 0.25
REGION_M = 25_000.0
REGION_STEP_M = 500.0  # the region is sampled on a grid this fine
ARID_FORMS = {FOREST: SCRUB_RED, WOODLAND: MULGA, HEATH: MULGA, BARE: BARE_RED, PASTURE: PASTURE_DRY}
# The other way about, where the climate is neither dry nor tropical. Saltbush and salt lakes stay: they're samphire flats
# and lagoons there, and the temperate look has ground for both.
TEMPERATE_FORMS = {SCRUB_RED: FOREST, MULGA: WOODLAND, HUMMOCK_W: WOODLAND, HUMMOCK: TUSSOCK}
ALPINE_FROM_M = 1300.0
ALPINE_FROM = (TUSSOCK, WET, HEATH, BARE)
WOODY = (FOREST, WOODLAND, SCRUB_RED, MULGA, SAVANNA)
# In the savanna look: grassy woodland is savanna, cleared land dry pasture; and NVIS's shrubby eucalypt, paperbark and
# mixed tropical woodlands are savanna too, where no state map says otherwise. Vine thicket and mangrove stay forest.
SAVANNA_FORMS = {WOODLAND: SAVANNA, PASTURE: PASTURE_DRY}
SAVANNA_NVIS = (4, 8, 11, 15, 16)

# ESA WorldCover 10 m v200 classes.
WC_TREE, WC_SHRUB, WC_GRASS, WC_CROP, WC_BUILT, WC_BARE = 10, 20, 30, 40, 50, 60
WC_SNOW, WC_WATER, WC_WETLAND, WC_MANGROVE, WC_MOSS = 70, 80, 90, 95, 100

# What CLUM's land use says about the ground (`land_use`).
USE_CROP, USE_PASTURE, USE_TOWN, USE_PLANTATION, USE_NATIVE = "crop", "pasture", "town", "plantation", "native"


CLEARED = "cleared"  # a state map's word that a point isn't native vegetation (NSW SVTM's "Not classified")

# NSW's State Vegetation Type Map (SVTM, C2.0.M2.2): each PCT's formation names its class (`svtm_class`), unless its
# vegetation class is one of SVTM_CLASS. Shrubby forests are forest; forests with grass in the understorey are
# woodland, as NVIS's grassy open forest is.
SVTM_FORMATION = {
    "Rainforests": FOREST,
    "Wet Sclerophyll Forests (Shrubby sub-formation)": FOREST,
    "Wet Sclerophyll Forests (Grassy sub-formation)": WOODLAND,
    "Dry Sclerophyll Forests (Shrubby sub-formation)": FOREST,
    "Dry Sclerophyll Forests (Shrub/grass sub-formation)": WOODLAND,
    "Forested Wetlands": FOREST,  # swamp oak, paperbark and river oak forest
    "Grassy Woodlands": WOODLAND,  # with the snow gum of "Subalpine Woodlands", as NVIS 59
    "Semi-arid Woodlands (Grassy sub-formation)": WOODLAND,  # box, coolibah and brigalow on grey clays
    "Semi-arid Woodlands (Shrubby sub-formation)": SCRUB_RED,  # cypress, belah, mallee and box over shrubs, red soil
    "Grasslands": TUSSOCK,
    "Heathlands": HEATH,
    "Alpine Complex": ALPINE,
    "Freshwater Wetlands": WET,  # sedgeland, bog and lignum (its swamp heath is heath: SVTM_CLASS)
    "Saline Wetlands": WET,  # saltmarsh
    "Arid Shrublands (Chenopod sub-formation)": CHENOPOD,
    "Arid Shrublands (Acacia sub-formation)": MULGA,
}
SVTM_CLASS = {
    "Alpine Bogs and Fens": WET,
    "Mangrove Swamps": FOREST,  # NVIS 40
    "Inland Saline Lakes": SALT,
    "Inland Riverine Forests": WOODLAND,  # river red gum over grass and sedge on flooded flats
    "Gibber Transition Shrublands": CHENOPOD_W,  # gidgee and whitewood over chenopods
    # Wet heath: tall to closed heathland of banksia, tea-tree and paperbark over a dense sedge layer, on waterlogged
    # sand and peat (most of BioNet's 30 PCTs in it; a few are sedgeland). Heath, not open wetland, as Victoria's
    # "Wet Heathland" EVC is. The SVTM's other heath outside "Heathlands", "Alpine Heaths", stays alpine.
    "Coastal Heath Swamps": HEATH,
}
SVTM_NOT_NATIVE = "Not classified"  # PCT 0: inside NSW, not native vegetation (cleared land, towns, plantations)


def svtm_class(formation: str, veg_class: str) -> str:
    """The class of an SVTM Plant Community Type, from its formation and vegetation class (the mirror's table):
    CLEARED for "Not classified", "" for a formation this doesn't know (NVIS then decides)."""
    if formation == SVTM_NOT_NATIVE:
        return CLEARED
    return SVTM_CLASS.get(veg_class) or SVTM_FORMATION.get(formation, "")


# Victoria's Ecological Vegetation Classes (NV2005_EVCBCS): an EVC's name says its structure and understorey
# ("Grassy Dry Forest", "Heathy Woodland", "Swampy Riparian Complex", "Alpine Grassland"), so its class comes from
# the words of its name (`evc_class`), else its EVC group's (EVC_GROUP). A mosaic or complex ("Plains Grassy
# Woodland/Gilgai Wetland Mosaic") takes its first EVC's.
EVC_GROUP = {
    "Rainforests": FOREST,
    "Wet or Damp Forests": FOREST,
    "Lowland Forests": FOREST,
    "Dry Forests": FOREST,
    "Riparian Scrubs or Swampy Scrubs and Woodlands": FOREST,  # riparian forest, scrub and thicket
    "Box Ironbark Forests or dry/lower fertility Woodlands": WOODLAND,
    "Plains Woodlands or Forests": WOODLAND,
    "Lower Slopes or Hills Woodlands": WOODLAND,
    "Herb-rich Woodlands": WOODLAND,
    "Riverine Grassy Woodlands or Forests": WOODLAND,
    "Montane Grasslands, Shrublands or Woodlands": WOODLAND,
    "Heathy Woodlands": HEATH,  # open eucalypts over heath, as NVIS's banksia woodland
    "Heathlands": HEATH,
    "Coastal Scrubs Grasslands and Woodlands": HEATH,
    "Rocky Outcrop or Escarpment Scrubs": HEATH,
    "Wetlands": WET,
    "Salt-tolerant and/or succulent Shrublands": WET,  # saltmarsh; samphire and salt lakes by name
    "Plains Grasslands and Chenopod Shrublands": TUSSOCK,
    "Mallee": SCRUB_RED,
    "Sub-alpine Grasslands, Shrublands or Woodlands": ALPINE,
}
EVC_NOT_NATIVE = "No native vegetation recorded"  # water bodies, beaches, rock: by name, else NVIS decides
EVC_NOT_NATIVE_CLASS = {"Dunes": BARE, "Sandy Beach": BARE, "Bare Rock": BARE, "Rocky Shore": BARE,
                        "Alpine Crag Complex": ALPINE}
_EVC_WET = ("Swamp", "Wetland", "Marsh", "Saltmarsh", "Sedg", "Lignum", "Aquatic", "Billabong", "Lagoon", "Reed",
            "Lake", "Pond", "Meadow", "Rushy")


def evc_class(name: str, group: str) -> str:
    """The class of a Victorian EVC from its name and EVC group (the mirror's table); "" where it says nothing
    about the ground (water bodies, unknown), so NVIS decides. Alpine and sub-alpine EVCs are alpine, their bogs
    and fens wetland and their snow gum woodland woodland; heathy EVCs are heath, unless forest; swampy, sedgy and
    other wetland EVCs are wetland, unless forest; grassy forest and woodland are woodland."""
    first = name.strip().removeprefix("Mosaic of ").split("/")[0].strip()

    def has(*words: str) -> bool:
        return any(w in first for w in words)

    treed = has("Woodland", "Forest")
    if group == EVC_NOT_NATIVE:
        return EVC_NOT_NATIVE_CLASS.get(first, "")
    if has("Peatland", "Fen", "Bog"):
        return WET
    if has("Alpine", "alpine", "Snowpatch"):
        return WOODLAND if treed else ALPINE
    if has("Mangrove", "Rainforest", "Vine-rich"):
        return FOREST
    if has("Saline Lake"):
        return SALT
    if has("Samphire"):
        return CHENOPOD
    if has("Chenopod"):
        return CHENOPOD_W if has("Woodland", "Mallee") else CHENOPOD
    if has("Mallee"):
        return SCRUB_RED
    if has(*_EVC_WET):
        return FOREST if has("Forest") else WET
    if has("Heath", "Banksia"):
        return FOREST if has("Forest") and group != "Heathy Woodlands" else HEATH
    if has("Grassland", "Herbland", "Herbfield"):
        return TUSSOCK
    if has("Grassy") and treed:
        return WOODLAND
    if has("Shrubland") and not treed and EVC_GROUP.get(group) in (WOODLAND, TUSSOCK, HEATH, SCRUB_RED):
        return HEATH
    return EVC_GROUP.get(group, "")


# Queensland's Regional Ecosystems (remnant 2021, v13.1): each polygon's dominant Broad Vegetation Group at 1:1M
# (`dbvg1m`, 98 groups such as "29b") gives its class (`qld_re_class`) by the group's number (QLD_BVG_GROUP), or by
# the group itself (QLD_BVG) where groups under one number differ. Then the words of the dominant RE's own
# description (REDD: its short description, structure and wetland system; a vegetation community such as
# "12.8.14a" has its own paragraph) refine it, as an EVC's name does: heath, chenopods, spinifex, sedgeland, grassland
# and shrubland among woodland groups, and rainforest and shrubby forest among grassy ones.
QLD_BVG_GROUP = {
    **{n: FOREST for n in range(1, 9)},  # rainforest, vine thicket, wet tall open forest
    **{n: WOODLAND for n in range(9, 19)},  # eucalypt open forest and woodland, mostly over grass
    19: HUMMOCK_W,  # eucalypt low open woodland over spinifex
    20: FOREST,  # cypress pine (NVIS: Callitris forest)
    21: WOODLAND,  # Melaleuca viridiflora low woodland over grass
    22: FOREST,  # Melaleuca swamp forest (as the SVTM's forested wetlands)
    23: MULGA,
    24: FOREST,  # lancewood and bendee thicket on residuals
    25: FOREST,  # brigalow
    26: MULGA,  # gidgee and blackwood: Acacia woodland over a sparse ground layer
    27: WOODLAND,  # boree, whitewood and beefwood low open woodland on the downs
    28: HEATH,  # coastal dune complexes
    29: HEATH,
    30: TUSSOCK,  # Mitchell grass and bluegrass
    31: TUSSOCK,  # forbland and short grass on downs (chenopods by the RE's words)
    32: TUSSOCK,
    33: HUMMOCK,
    34: WET,  # lacustrine and palustrine wetlands
    35: FOREST,  # mangroves
}
QLD_BVG = {
    "16d": BARE,  # river beds, open water, sand or rock
    "21b": HEATH,  # Melaleuca tall shrubland
    "24b": HEATH,  # Senna open shrubland
    "28b": FOREST, "28c": FOREST, "28e": FOREST,  # Acacia, Asteromyrtus and swamp box forest behind the dunes
    "28d": BARE,  # sand cays
    "35b": SALT,  # bare saltpans and samphire
}
QLD_RE_NOT_RE = {"sand": BARE}  # sand in water; non-remnant, plantation, water, ocean, estuary and the rest: ""
_QLD_CHENOPOD = ("atriplex", "maireana", "saltbush", "bluebush", "chenopod")
_QLD_SAMPHIRE = ("tecticornia", "samphire", "halosarcia")
_QLD_WET = ("sedgeland", "swamp", "lagoon", "lake", "marsh", "bog", "fernland", "rushland", "eleocharis",
            "spikerush", "waterhole")
_QLD_RAINFOREST = ("vine forest", "vine thicket", "vine fern", "rainforest", "vineland", "fern forest", "fern thicket",
                   "mangrove")
_QLD_BARE = ("bare", "rock pavement", "saltpan", "salt pan", "mud flat", "mudflat")
_QLD_OPEN = ("grassland", "sedgeland", "herbland", "forbland")
# The formations a description may lead with: the first one it names is the RE's (its dominant species come first).
_QLD_FORMS = (*_QLD_RAINFOREST, *_QLD_BARE, *_QLD_OPEN, "woodland", "forest", "thicket", "shrubland", "scrub",
              "heath", "fernland")
_QLD_TREED = (*_QLD_RAINFOREST, "woodland", "forest", "thicket")


def qld_re_class(re1: str, bvg: str, description: str = "", structure: str = "", wetland: str = "") -> str:
    """The class of a Queensland Regional Ecosystem polygon from its dominant RE (`re1`) and dominant Broad Vegetation
    Group (`dbvg1m`), with the RE's description, structure and wetland system from the REDD (the mirror's table);
    "" for non-remnant land, plantations, water and anything unknown, so CLUM and NVIS decide.

    The group gives the class; the description refines it by the formation it leads with ("Triodia pungens hummock
    grassland", "Eucalyptus crebra woodland with patches of semi-evergreen vine thicket": woodland) and the plants it
    names. Spinifex (Triodia), chenopods and samphire, and heath, count wherever they're named in a woody or
    shrubby RE, but in a grassland or sedgeland only among the dominant species before it ("Astrebla tussock
    grassland ... occasionally with Chenopodium" stays grassland)."""
    re1, bvg = re1.strip(), bvg.strip()
    if not re1 or not re1[0].isdigit():
        return QLD_RE_NOT_RE.get(re1, "")
    number = "".join(ch for ch in bvg if ch.isdigit())
    base = QLD_BVG.get(bvg) or (QLD_BVG_GROUP.get(int(number), "") if number else "")
    if not base:
        return ""
    text = " " + "".join(ch if ch.isalnum() or ch in "-/" else " " for ch in description.lower()) + " "
    form = structure.lower()
    at = {w: text.find(f" {w}") for w in _QLD_FORMS}
    named = {w: i for w, i in at.items() if i >= 0}
    lead = min(named, key=lambda w: (named[w], -len(w))) if named else ""
    cut = named.get(lead, len(text))

    def has(*words: str) -> bool:
        return any(f" {w}" in text for w in words)

    def said(*words: str) -> bool:
        """Named, or in a grassland or sedgeland named before its formation."""
        if lead in _QLD_OPEN:
            return any(0 <= text.find(f" {w}") < cut for w in words)
        return has(*words)

    treed = any(w in form for w in ("forest", "woodland")) if form else lead in _QLD_TREED
    if lead in _QLD_RAINFOREST or form in ("closed forest", "low closed forest", "closed vineland"):
        return FOREST
    if lead in _QLD_BARE or form == "bare":
        return base if base == WET else SALT if base == SALT or lead in ("saltpan", "salt pan") else BARE
    if said("triodia") or "hummock" in form:
        return HUMMOCK_W if treed else HUMMOCK
    if said(*_QLD_CHENOPOD):
        return CHENOPOD_W if treed else CHENOPOD
    if said(*_QLD_SAMPHIRE) and not treed:
        return SALT if base == SALT else CHENOPOD
    if said("heath") or "heath" in form:
        return FOREST if lead == "forest" else HEATH
    if not treed and base != BARE and ("sedgeland" in form or lead in ("sedgeland", "fernland") or has(*_QLD_WET)
                                       or wetland in ("Palustrine", "Lacustrine")):
        return WET
    if not treed and ("grassland" in form or lead == "grassland"):
        return TUSSOCK
    if not treed and ("shrubland" in form or "scrub" in form or lead in ("shrubland", "scrub")):
        return base if base in (MULGA, SCRUB_RED, CHENOPOD, HEATH, SALT, BARE) else HEATH
    if treed and has("grassy"):
        return WOODLAND
    if treed and (has("shrubby", "ferns", "fern") or form == "tall open forest"):
        return FOREST
    return base


def nvis_classes(codes: np.ndarray) -> np.ndarray:
    """The class of each NVIS subgroup number (UNKNOWN for 99, no data and anything unnamed)."""
    c = np.asarray(codes, dtype=np.int64)
    return _NVIS_LOOKUP[np.clip(c, 0, 255)]


def land_use(codes: np.ndarray) -> np.ndarray:
    """What CLUM's ALUM v8 codes say about the ground: USE_CROP, USE_PASTURE, USE_TOWN, USE_PLANTATION,
    USE_NATIVE (conservation and native forest, 110-229), or "" (transport, services and recreation, water, no
    data: nothing about the ground)."""
    c = np.asarray(codes, dtype=np.int64)
    out = np.full(c.shape, "", dtype=object)

    def within(*ranges):
        return np.logical_or.reduce([(c >= lo) & (c <= hi) for lo, hi in ranges])

    out[within((110, 229))] = USE_NATIVE
    out[within((310, 314), (410, 414))] = USE_PLANTATION
    out[within((330, 339), (430, 439))] = USE_CROP
    # Pasture, horticulture and land in transition; farm infrastructure, intensive uses and rural residential;
    # utilities. Not 550-559 (services and recreation) nor 570-579 (transport).
    out[within((320, 329), (340, 369), (420, 429), (440, 469), (510, 539), (542, 549), (560, 569))] = USE_PASTURE
    out[within((540, 541))] = USE_TOWN
    return out


def arid_share(codes: np.ndarray) -> float:
    """The arid-only classes' share of the native vegetation among NVIS subgroup numbers (a region's sample)."""
    k = nvis_classes(codes)
    native = ~np.isin(k, [PASTURE, UNKNOWN, WATER])
    return float(np.isin(k[native], list(ARID_ONLY)).mean()) if native.any() else 0.0


def savanna_cover(codes: np.ndarray, lat: float) -> float | None:
    """The crown cover of a savanna track (`core.savanna`), from the region's NVIS subgroup numbers and the road's
    latitude; None where it isn't in savanna country."""
    k = nvis_classes(codes)
    native, arid_only = ~np.isin(k, [PASTURE, UNKNOWN, WATER]), np.isin(k, list(ARID_ONLY))
    of_rest, of_native = savanna.shares(np.asarray(codes), arid_only, native)
    return savanna.crown_cover(codes) if savanna.is_savanna(of_rest, of_native, arid_share(codes), lat) else None


def is_arid(share: float) -> bool:
    return share >= ARID_SHARE


def classify(nvis: np.ndarray, worldcover: np.ndarray, elevation: np.ndarray | None = None,
             clum: np.ndarray | None = None, *, arid: bool = False, state: np.ndarray | None = None,
             tropical: bool = False, dry: bool = False, temperate: bool = False) -> np.ndarray:
    """Each point's class key (`grass.BY_KEY`) from what each source says there (module docstring): NVIS subgroup
    numbers, WorldCover classes, heights (or None: no alpine), CLUM's ALUM codes (or None: no land use), and a state
    map's classes (or None): a class key, CLEARED, or "" where the state map says nothing and NVIS decides. `dry`: the
    grass is straw, outside the arid and savanna looks, so cleared land is dry pasture. `temperate`: a climate with no
    red ground."""
    base = nvis_classes(nvis)
    by_state = np.zeros(len(base), dtype=bool)
    if state is not None:
        s = np.asarray(state, dtype=object)
        said = s != ""
        base[said] = np.where(s[said] == CLEARED, PASTURE, s[said])
        by_state = said & (s != CLEARED)
    wc = np.asarray(worldcover, dtype=np.int64)
    k = base.copy()
    if arid or tropical:
        for a, b in (ARID_FORMS if arid else SAVANNA_FORMS).items():
            k[k == a] = b
    elif temperate:
        for a, b in TEMPERATE_FORMS.items():
            k[k == a] = b
    if dry:
        k[k == PASTURE] = PASTURE_DRY
    pasture, forest = PASTURE_DRY if arid or tropical or dry else PASTURE, SCRUB_RED if arid else FOREST
    if tropical:
        k[~by_state & np.isin(np.asarray(nvis), SAVANNA_NVIS)] = SAVANNA
    bush = SAVANNA if tropical else forest  # native trees on a cell NVIS calls cleared
    grassy = MULGA if arid else SAVANNA if tropical else WOODLAND
    lu = land_use(clum) if clum is not None else np.full(len(k), "", dtype=object)
    if clum is not None:
        k[lu == USE_PLANTATION] = forest
        cleared = np.isin(base, [PASTURE, ROUGH, UNKNOWN])
        k[cleared & (lu == USE_CROP)] = CROP
        k[cleared & (lu == USE_PASTURE)] = pasture
        town = cleared & (lu == USE_TOWN)
        lawns = PASTURE if dry else pasture  # watered, unlike the paddocks
        k[town] = np.where(wc[town] == WC_TREE, grassy, lawns)
        k[(base == PASTURE) & (wc == WC_TREE) & (lu == USE_NATIVE)] = bush
        paddock = (np.isin(k, WOODY) & np.isin(wc, (WC_GRASS, WC_CROP, WC_BARE))
                   & np.isin(lu, [USE_PASTURE, USE_CROP]))
        k[paddock] = np.where(lu[paddock] == USE_CROP, CROP, pasture)
    k[(base == PASTURE) & (wc == WC_TREE) & (lu == "")] = grassy
    k[(k == forest) & (wc == WC_GRASS)] = grassy  # a clearing
    # A bare paddock is ploughed or grazed out, not rock: a crop stays one, and dry pasture has its own bare soil.
    soil = (k == CROP) | (dry & (k == PASTURE_DRY))
    k[(wc == WC_BARE) & (k != SALT) & ~soil] = BARE_RED if arid else BARE
    # A salt crust grows nothing: what does is its shore, or a lagoon by the sea, which NVIS counts with the salt lakes.
    k[(k == SALT) & np.isin(wc, (WC_TREE, WC_MANGROVE))] = bush
    k[(k == SALT) & ~by_state & np.isin(wc, (WC_SHRUB, WC_GRASS))] = CHENOPOD if arid else WET
    k[wc == WC_WETLAND] = WET
    k[(wc == WC_BUILT) & (k != PASTURE)] = pasture  # a town's lawns stay as they are
    k[k == UNKNOWN] = pasture
    k[(k == WATER) | (wc == WC_WATER)] = BARE_RED if arid else BARE
    if elevation is not None:  # where a state map doesn't say: it names alpine vegetation itself
        high = np.nan_to_num(np.asarray(elevation, dtype=float), nan=-1e9) >= ALPINE_FROM_M
        # Ground the vegetation maps call cleared up there, or WorldCover built, is a road's or a ski run's surrounds, not
        # a paddock, unless the land use says one: Kosciuszko Road ran through a strip of pasture 200 m wide.
        cleared_top = (k == pasture) & ~np.isin(lu, [USE_PASTURE, USE_CROP, USE_TOWN])
        k[high & ~by_state & (np.isin(k, ALPINE_FROM) | cleared_top | (wc == WC_MOSS))] = ALPINE
    if state is not None:  # bare rock in a state map's alpine country: alpine ground has its own rock
        k[by_state & (base == ALPINE) & (k == (BARE_RED if arid else BARE))] = ALPINE
    return k


def state_classes(sample: Callable[[np.ndarray, np.ndarray], np.ndarray], classes: dict[int, str],
                  no_data: int | None = None) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """A sampler of a state map's classes (`classify`'s `state`) from a sampler of its numbers (PCTs, EVCs) and
    each number's class (`svtm_class`, `evc_class`): "" for a number not in `classes`, and for `no_data`."""
    size = max([*classes, 0, no_data or 0]) + 1
    lookup = np.full(size, "", dtype=object)
    for n, k in classes.items():
        lookup[n] = k
    if no_data is not None:
        lookup[no_data] = ""

    def at(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        n = np.asarray(sample(x, y), dtype=np.int64)
        out = np.full(len(n), "", dtype=object)
        ok = (n >= 0) & (n < size)
        out[ok] = lookup[n[ok]]
        return out

    return at


Sampler = Callable[[np.ndarray, np.ndarray], np.ndarray]


class RasterGroundMap(grass.GroundMap):
    """Ground classes over a mainland corridor, from samplers of each source (x, y in the region's CRS -> values):
    `nvis` (subgroup numbers), `worldcover` (classes), `elevation` (heights), `clum` (ALUM codes) and `states` (state
    maps' classes, `state_classes`, each with its credit; at a point the first that says anything, so a road along a
    border takes each state's own), each but NVIS optional. The class at a point is `classify`'s; `materials` is
    `GroundMap`'s (warped edges, far forest as canopy). A state map is credited once it has classed a point."""

    def __init__(self, nvis: Sampler, *, worldcover: Sampler | None = None, elevation: Sampler | None = None,
                 clum: Sampler | None = None, states: tuple = (), arid_share: float = 0.0,
                 savanna_cover: float | None = None, summer: int = grass.GREEN, temperate: bool = False,
                 attributions: tuple = (), notes: tuple[str, ...] = ()):
        self.states = tuple(states)  # (sampler, credit) pairs
        self._used: set[int] = set()
        super().__init__([], attributions=attributions)
        self.nvis, self.worldcover, self.elevation, self.clum = nvis, worldcover, elevation, clum
        self.arid_share = arid_share
        self.savanna_cover = savanna_cover  # the crown cover of a track in savanna country, else None
        self.look = (grass.SAVANNA_LOOK if savanna_cover is not None else
                     grass.ARID if is_arid(arid_share) and not temperate else grass.cured(grass.TEMPERATE, summer))
        self.temperate = temperate  # neither dry nor tropical: no red ground, whatever NVIS says grows there
        self.notes = tuple(notes)  # what was missing, for grass.json

    @property
    def attributions(self) -> tuple:
        """The sources' credits, with each state map's once it has classed a point."""
        return self._credits + tuple(c for i, (_, c) in enumerate(self.states) if i in self._used)

    @attributions.setter
    def attributions(self, value) -> None:
        self._credits = tuple(value)

    def state(self, x: np.ndarray, y: np.ndarray) -> np.ndarray | None:
        """The state maps' class at each point (`classify`'s `state`), or None without any."""
        if not self.states:
            return None
        out = np.full(len(x), "", dtype=object)
        for i, (sample, _) in enumerate(self.states):
            gap = out == ""
            if not gap.any():
                break
            said = sample(x[gap], y[gap])
            if (said != "").any():
                out[gap] = said
                self._used.add(i)
        return out

    def __len__(self) -> int:
        return 1  # never empty: every point has a class

    def classes(self, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        if not len(xy):
            return np.full(0, UNKNOWN, dtype=object)
        x, y = xy[:, 0], xy[:, 1]
        wc = self.worldcover(x, y) if self.worldcover is not None else np.zeros(len(xy), dtype=np.int64)
        return classify(self.nvis(x, y), wc, self.elevation(x, y) if self.elevation is not None else None,
                        self.clum(x, y) if self.clum is not None else None, arid=self.look is grass.ARID,
                        tropical=self.look is grass.SAVANNA_LOOK, state=self.state(x, y), temperate=self.temperate,
                        dry=self.look.key in ("temperate_straw", "temperate_dry"))


def region_points(centre_xy: np.ndarray, reach_m: float = REGION_M, step_m: float = REGION_STEP_M) -> np.ndarray:
    """Points on a `step_m` grid within `reach_m` of the centreline: where `arid_share` samples NVIS."""
    from scipy.spatial import cKDTree

    xy = np.asarray(centre_xy, dtype=float).reshape(-1, 2)
    line = np.vstack([xy[::max(1, len(xy) // 2000)], xy[-1:]])  # a few thousand points: metres off at 25 km
    (x0, y0), (x1, y1) = line.min(axis=0) - reach_m, line.max(axis=0) + reach_m
    gx, gy = np.meshgrid(np.arange(x0, x1, step_m) + step_m / 2, np.arange(y0, y1, step_m) + step_m / 2)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    d = cKDTree(line).query(pts, distance_upper_bound=reach_m)[0]
    return pts[d <= reach_m]
