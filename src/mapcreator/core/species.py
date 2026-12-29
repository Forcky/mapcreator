"""Which kind of tree stands where: a model family for every tree, from a vegetation map: TASVEG in Tasmania
(`VegetationMap`), NSW's State Vegetation Type Map in NSW (`SvtmMap`), Queensland's Regional Ecosystems in Queensland
(`QldReMap`), NVIS elsewhere (`NvisMap`).

In Tasmania a tree's family comes from the vegetation community it stands in (`Community.code`, TASVEG's VEGCODE):
- **Woody communities** name their family directly: dry eucalypt (smooth or rough bark), wet eucalypt,
  rainforest, tea-tree and paperbark, wattle, plantations. Mixed wet forest names two layers ("eucalypts
  over rainforest", "over Leptospermum", "with broad-leaf shrubs"). There a crown at least `MIXED_SPLIT` of
  the tallest crowns within `MIXED_REACH_M` is the eucalypt, and a lower one the understorey.
- **Paddocks, towns and easements** (`FAL`, `FUR`, `FUM`, `FAC`...) take their scattered trees' species
  (`NOTABLE_TR`) when the map gives it, else the family of the nearest woody community within
  `PADDOCK_REACH_M`, else a smooth dry eucalypt, the common Tasmanian paddock tree.
- **Treeless communities** (grassland, moorland, highland, saltmarsh and wetland, water and sand) hold trees
  only where the canopy model measured one. Within `EDGE_M` of a woody community it takes that family (the
  map's lines are good to tens of metres); else a low crown is tea-tree (emergent shrubs), and a tall one the
  nearest woody community's family.

Real crowns from a canopy model are measured, so the map only retypes them: it never deletes one. Made-up
trees (WorldCover positions) are another matter: `keep_made_up` drops them where the map says there are no
trees, and thins them in paddocks and towns to the map's own scattered-tree cover.

On the mainland, NVIS 7.0's Major Vegetation Subgroups give each 100 m cell one dominant subgroup, and the
subgroup gives the family (`NVIS_SUBGROUPS`). The cells are too coarse to delete trees by, and the publisher
warns against analysing its non-native classes, so NVIS only types trees (`NvisMap.keep_made_up` keeps all).

In NSW the State Vegetation Type Map gives each 5 m cell a Plant Community Type (PCT), whose name lists its
dominant trees: "Narrow-leaved Ironbark - White Cypress Pine - Buloke tall open forest...", "Woronora Plateau
Scribbly Gum Woodland". A tree there is drawn from the families of the trees its PCT names, in equal shares
(`svtm_families`); a PCT that names none we know takes its vegetation class's family, else its formation's.
Cleared land and treeless PCTs take the nearest typed PCT within `SVTM_NEAREST_M`, as NVIS's cleared cells do.
It only types trees too, so far, and outside NSW the next map takes over.

In Queensland each polygon's dominant Regional Ecosystem (RE) has a description in the Herbarium's REDD that names its
canopy botanically: "Eucalyptus crebra +/- E. tereticornis, Corymbia tessellaris woodland", "Acacia harpophylla open
forest", "Semi-evergreen vine thicket". A tree is drawn from the families of the species it names, in equal shares
(`qld_re_families`): by genus where that settles it (Melaleuca tea-tree, Acacia wattle, Callitris cypress, Casuarina
she-oak), and for the eucalypts by species, as their bark is rough or smooth (`QLD_EUCALYPTS`). An RE that names no
tree we know takes its broad vegetation group's family (`QLD_BVG_FAMILY`); non-remnant land, plantations, water and
treeless REs take the nearest typed RE within `QLD_RE_NEAREST_M`. The REs are mapped to 100 m, so they only type
trees: where trees stand and how many is left as it was. Along a road the maps hand over in turn: SVTM in NSW,
then the REs in Queensland, then NVIS.

A made-up tree's height is invented too, so once typed it's drawn again from its family's range (`HEIGHT_M`):
a tea-tree a few metres tall, a wet-forest eucalypt tens of metres. Before, every made-up tree had a dry
eucalypt's height, which the height bands then turned into a eucalypt whatever its family.

Families are names, not models: `treefx.FAMILY_BANDS` says which models draw each family, and a family
whose own models aren't built yet borrows the nearest ones that are.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import shapely
from scipy.ndimage import distance_transform_edt, maximum_filter

from mapcreator.core import damp, ferns

DRY_SMOOTH, DRY_ROUGH, SNOW_GUM = "dry_smooth", "dry_rough", "snow_gum"
WET, RAINFOREST, CONIFER = "wet", "rainforest", "conifer"
TEA_TREE, WATTLE, BLACKWOOD, SHE_OAK, BANKSIA = "tea_tree", "wattle", "blackwood", "she_oak", "banksia"
REGROWTH, PINE, PLANTATION, WILLOW, MALLEE = "regrowth", "pine", "plantation_euc", "willow", "mallee"
# Street trees (`core.street_trees`), never from a vegetation map: a planted broadleaf (plane, pear, elm, oak, maple),
# and a street tree of unknown species, the default.
BROADLEAF, STREET = "broadleaf", "street"
# A planted broadleaf that turns in autumn (plane, elm, oak, maple, pear), whose models take the season's colour
# (`treefx.DECIDUOUS`). BROADLEAF is then the evergreen ones (brush box, fig, lilly pilly).
DECIDUOUS = "deciduous"
# The tropical savanna's (`core.savanna`): its open canopy, rough or smooth at eye level, and the small trees below it.
SAVANNA_ROUGH, SAVANNA_SMOOTH, SAVANNA_LOW = "savanna_rough", "savanna_smooth", "savanna_low"
# Europe's (`core.woods`): oak, ash, beech and their like, and spruce and fir.
OAK, SPRUCE = "oak", "spruce"
# What a street tree looks like where its council names its species (`street_look`): each a model of its own, or one of
# those at another width (`treefx.STREET_WIDTH`).
PALM_FEATHER, PALM_DATE, PALM_FAN, NORFOLK_PINE = "palm_feather", "palm_date", "palm_fan", "norfolk_pine"
PLANE, SHADE_TREE, UPRIGHT, EVERGREEN = "plane", "shade_tree", "upright", "evergreen"
FIG, JACARANDA, POINCIANA, STREET_SHE_OAK = "fig", "jacaranda", "poinciana", "street_she_oak"
STREET_LOOKS = (PALM_FEATHER, PALM_DATE, PALM_FAN, NORFOLK_PINE, PLANE, SHADE_TREE, UPRIGHT, EVERGREEN, FIG, JACARANDA,
                POINCIANA, STREET_SHE_OAK)
FAMILIES = (DRY_SMOOTH, DRY_ROUGH, SNOW_GUM, WET, RAINFOREST, CONIFER, TEA_TREE, WATTLE, BLACKWOOD, SHE_OAK,
            BANKSIA, REGROWTH, PINE, PLANTATION, WILLOW, MALLEE, BROADLEAF, STREET, SAVANNA_ROUGH, SAVANNA_SMOOTH,
            SAVANNA_LOW, DECIDUOUS, OAK, SPRUCE, *STREET_LOOKS)
# A made-up tree's height by family: (mean, spread, lowest, highest) in metres. Canopy-model crowns keep their
# measured heights.
HEIGHT_M = {
    DRY_SMOOTH: (18.0, 4.5, 8.0, 32.0), DRY_ROUGH: (18.0, 4.5, 8.0, 32.0), SNOW_GUM: (10.0, 3.0, 4.0, 18.0),
    WET: (35.0, 9.0, 15.0, 70.0), RAINFOREST: (22.0, 6.0, 8.0, 40.0), CONIFER: (18.0, 5.0, 8.0, 30.0),
    TEA_TREE: (6.0, 2.0, 3.0, 12.0), WATTLE: (8.0, 2.5, 4.0, 14.0), BLACKWOOD: (14.0, 5.0, 5.0, 30.0),
    # Coast banksia (B. integrifolia) grows 10-15 m; at tea-tree's height it barely showed from the road.
    SHE_OAK: (9.0, 3.0, 4.0, 16.0), BANKSIA: (9.0, 3.0, 4.0, 16.0), REGROWTH: (10.0, 4.0, 4.0, 22.0),
    PINE: (22.0, 6.0, 8.0, 40.0), PLANTATION: (25.0, 7.0, 10.0, 45.0), WILLOW: (12.0, 3.0, 6.0, 20.0),
    MALLEE: (6.0, 2.0, 4.0, 10.0),  # from 4 m: euc_young, which draws it, can't go below 3.6 m (the 0.3 clip)
    # Street trees with no height of their own (no canopy-model crown at them): kept small and pruned (estimate).
    BROADLEAF: (10.0, 3.0, 4.0, 20.0), STREET: (9.0, 3.0, 4.0, 18.0), DECIDUOUS: (10.0, 3.0, 4.0, 20.0),
    # The canopy's mean is that of four sites down the Northern Territory's rainfall gradient, its tallest Litchfield's
    # 25 m (the sources are in `core.savanna`); the spreads and the lower layer's mean are estimates.
    SAVANNA_ROUGH: (15.0, 3.0, 10.0, 25.0), SAVANNA_SMOOTH: (15.0, 3.0, 10.0, 25.0), SAVANNA_LOW: (6.5, 1.8, 4.0, 10.0),
    # Grown trees of a European wood and of a plantation about to be felled; round figures of our own.
    OAK: (14.0, 4.0, 5.0, 26.0), SPRUCE: (17.0, 5.0, 5.0, 32.0),
    # Street trees by their look, for a council that gives no height (Melbourne, Adelaide's neighbours). Means and spreads
    # are round figures from the trees Sydney, the Gold Coast and Adelaide measured (Dec 2026): 9.3 and 7.7 m for feather
    # palms, 8.4 and 11.5 m for fan palms, 13 m for Norfolk pines, 16 and 10 m for planes, 9 and 6 m for jacarandas,
    # 14 and 11 m for she-oaks. Shade trees keep DECIDUOUS's.
    PALM_FEATHER: (8.0, 3.5, 3.0, 18.0), PALM_DATE: (7.5, 3.5, 3.0, 15.0), PALM_FAN: (10.0, 4.0, 3.5, 22.0),
    NORFOLK_PINE: (13.5, 6.0, 3.0, 27.0), PLANE: (13.0, 4.5, 4.0, 25.0), SHADE_TREE: (10.0, 3.0, 4.0, 20.0),
    UPRIGHT: (6.5, 2.5, 3.0, 16.0), EVERGREEN: (8.5, 3.0, 3.0, 20.0), FIG: (12.0, 4.5, 4.0, 25.0),
    JACARANDA: (7.5, 2.5, 3.0, 16.0), POINCIANA: (6.0, 2.5, 3.0, 14.0), STREET_SHE_OAK: (11.5, 4.0, 3.5, 22.0),
}

MIXED_SPLIT = 0.6  # share of the local tallest crown above which a crown in mixed wet forest is the eucalypt
MIXED_REACH_M = 50.0
PADDOCK_REACH_M = 50.0
# Garden trees in Tasmania's towns (`garden_trees`): no source gives a private garden's species, so a share of the crowns
# in TASVEG's urban areas is drawn as deciduous broadleaves. Both numbers are estimates.
URBAN_CODE = "FUR"
GARDEN_DECIDUOUS_SHARE = 0.35
GARDEN_MAX_M = 18.0  # a taller crown in a town is more likely a gum that was there first
EDGE_M = 20.0
EMERGENT_SHRUB_M = 8.0  # a crown in treeless country lower than this is tea-tree
# TASVEG's scattered trees are "< 5% crown cover": 0.05 x 10,000 m2 / (pi x 5 m x 5 m) is 6.4 trees a
# hectare with 10 m crowns.
PADDOCK_TREES_PER_HA = 6.0
# Canopy-model heights are capped by where a crown stands: forest (eucalypt, rainforest, plantation) has real
# 50-60 m trees, while a crown far taller than that in a paddock or town is an artefact (a mast, a cliff edge;
# 100 m and 65 m on the Huon Highway).
FOREST_HEIGHT_M, OTHER_HEIGHT_M = 90.0, 45.0
PLANTATIONS = frozenset("FPS FPH FPU".split())

# Woody communities, by TASVEG code (research/TREE_SPECIES.md section 6a). Bark follows each code's dominant
# species: smooth gums against stringybarks, peppermints and the rough-butted ashes.
_CODES = {
    DRY_SMOOTH: "DGL DVG DVC DVF DRI DPU DTD DTG DTO DCR DGW DPE DMO DRO DBA DKW DMW DDP",
    DRY_ROUGH: "DOB DAD DAS DAM DAZ DAC DSC DNI DSO DSG DDE DOV DOW DFP",
    SNOW_GUM: "DPD DPO DCO WSU",
    WET: "WOU WRE WGL WVI WDU WDA WBR WGK WNU",
    RAINFOREST: "RMT RML RMS RMU RCO RSH RFE",
    CONIFER: "RKP RKS RKX RPP RPF RPW RHP",
    TEA_TREE: "NLE NLA NLM NLN NME SLS SLL SLG SMR SMP SRF SWW SWR SSC SCA SED SRE SBR SKA MBS",
    WATTLE: "NAD NBA SAL",
    BLACKWOOD: "NAR NAF",
    SHE_OAK: "NAV NAL",
    BANKSIA: "NBS SBM",
    PINE: "FPS NCR",
    PLANTATION: "FPH FPU",
    REGROWTH: "FRG",
}
WOODY = {code: family for family, codes in _CODES.items() for code in codes.split()}
# Mixed wet forest: the code's middle letter is the eucalypt (O obliqua, N nitida, D delegatensis), the last
# the understorey.
MIXED = {f"W{e}{u}": under for e in "OND" for u, under in (("R", RAINFOREST), ("L", TEA_TREE), ("B", BLACKWOOD))}
PADDOCK = frozenset("FAL FUR FUM FAC FPF FWU".split())
# Modified land with no trees at all: marram grass, spartina marsh and permanent easements.
TREELESS_MODIFIED = frozenset("FMG FSM FPE".split())
TREELESS_GROUPS = frozenset("GMHAO")
# Scattered trees in paddocks, by NOTABLE_TR code; anything else named is taken as a eucalypt.
NOTABLE = {"PR": PINE, "HM": PINE, "AV": SHE_OAK, "MY": RAINFOREST, "AX": BLACKWOOD, "BM": BANKSIA}

# NVIS 7.0 Major Vegetation Subgroups (the raster's MVS numbers) by family; research/TREE_SPECIES.md section 6a.
# Dry open forests with a shrubby understorey are mostly stringybark and peppermint (rough bark); grassy and open
# woodlands mostly gums and boxes (drawn smooth). Grassland, water, bare ground and the cleared class keep any
# made-up tree there as a paddock gum: NVIS only types.
_SUBGROUPS = {
    RAINFOREST: (1, 2, 6, 11, 62),
    WET: (3, 54, 60),
    DRY_ROUGH: (4,),
    DRY_SMOOTH: (5, 7, 8, 9, 10, 16, 18, 19, 47, 48, 53, 56, 59, 65, 79),
    CONIFER: (12, 70),
    WATTLE: (13, 20, 21, 22, 23, 24, 25, 45, 51, 52),
    BLACKWOOD: (14,),
    TEA_TREE: (15, 28, 30, 32, 40, 49, 57, 58, 75, 80),
    SHE_OAK: (26, 71, 72, 73, 74),
    MALLEE: (27, 29, 55, 61, 66, 67, 68, 69),
    BANKSIA: (50,),
    REGROWTH: (90, 91),
}
NVIS_SUBGROUPS = {mvs: family for family, numbers in _SUBGROUPS.items() for mvs in numbers}
# Subgroups that say nothing about the trees standing in them: grassland, sedgeland, chenopod shrubland, water
# and bare ground, unclassified, unknown, and "Cleared, non-native vegetation, buildings" (towns and gardens:
# 80% of Dandenong Tourist Rd's trees). A tree there takes the family of the nearest cell with trees within
# NVIS_NEAREST_M, as a Tasmanian paddock tree takes its nearest woody community's; else a paddock gum.
NVIS_UNTYPED = frozenset({0, 17, 31, 33, 34, 35, 36, 37, 38, 39, 41, 42, 43, 44, 46, 63, 64, 92, 93, 97, 98, 99})
NVIS_NEAREST_M = 200.0

# SVTM: each vegetation formation's family, the default for its classes and PCTs. Formations not here
# (grassland, wetland, saltmarsh, chenopod shrubland, the alpine complex, and "Not classified") are untyped.
_SVTM_FORMATIONS = {
    "Rainforests": RAINFOREST,
    "Wet Sclerophyll Forests (Shrubby sub-formation)": WET,
    "Wet Sclerophyll Forests (Grassy sub-formation)": WET,
    # Stringybarks, peppermints and bloodwoods; the grassy forests and woodlands are gums and boxes, as for NVIS.
    "Dry Sclerophyll Forests (Shrubby sub-formation)": DRY_ROUGH,
    "Dry Sclerophyll Forests (Shrub/grass sub-formation)": DRY_SMOOTH,
    "Grassy Woodlands": DRY_SMOOTH,
    "Forested Wetlands": DRY_SMOOTH,  # river red gum
    "Semi-arid Woodlands (Grassy sub-formation)": DRY_ROUGH,  # black box, coolabah, poplar box
    "Semi-arid Woodlands (Shrubby sub-formation)": DRY_ROUGH,
    "Heathlands": TEA_TREE,
    "Arid Shrublands (Acacia sub-formation)": WATTLE,
}
# Vegetation classes whose trees aren't their formation's.
_SVTM_CLASSES = {
    "Subalpine Woodlands": SNOW_GUM,
    "Southern Wattle Dry Sclerophyll Forests": WATTLE,
    "Coastal Swamp Forests": TEA_TREE,  # paperbark and swamp mahogany
    "Coastal Floodplain Wetlands": TEA_TREE,  # paperbark, swamp turpentine and swamp oak
    "Eastern Riverine Forests": SHE_OAK,  # river oak
    "Mangrove Swamps": TEA_TREE,  # low, dense crowns
    "Coastal Heath Swamps": TEA_TREE,  # wet heath: tea-tree, paperbark and banksia
    "Brigalow Clay Plain Woodlands": WATTLE,
    "Riverine Plain Woodlands": WATTLE,  # weeping myall
    "Dune Mallee Woodlands": MALLEE,
    "Sand Plain Mallee Woodlands": MALLEE,
    "Semi-arid Sand Plain Woodlands": SHE_OAK,  # belah and black oak
    "Riverine Sandhill Woodlands": CONIFER,  # white cypress pine
    "Wallum Sand Heaths": BANKSIA,
}
# The trees a PCT's name may list, by family, ignoring case. Where patterns overlap the earlier wins, so a snow
# gum isn't a gum and a rough-barked apple isn't an apple. In wet forest a named eucalypt is the formation's own
# family; elsewhere its bark decides, as for TASVEG's dry forest.
_NAMED_TREES = (
    (SNOW_GUM, "Snow Gum|Sally"),
    (MALLEE, "Mallee"),
    (CONIFER, "Cypress Pine|Cypress|Pine"),  # Callitris; a hoop pine's PCT is rainforest
    (SHE_OAK, "She[- ]?Oak|Oak|Buloke|Belah|Casuarina"),
    (TEA_TREE, "Paperbark|Melaleuca|Tea[- ]?tree|Leptospermum|Kunzea|Broombush|Mangrove"),
    (WATTLE, "Wattle|Acacia|Mulga|Gidgee|Brigalow|Myall|Nelia|Yarran|Currawang|Boree|Lancewood|Ironwood|Coobah|"
             "Dead Finish"),
    (BANKSIA, "Banksia"),
    (DRY_ROUGH, "Rough-barked Apple|Ironbark|Stringybark|Peppermint|Box|Bloodwood|Mahogany|Messmate|Blackbutt|"
                "Tallowwood|Ash|Coolabah|Coolibah|Bangalay|Carbeen|Turpentine(?! Bush)"),
    (DRY_SMOOTH, "Gum|Apple|Angophora"),
)
_NAMED = re.compile("|".join(rf"(?P<{family}>\b(?:{p})\b)" for family, p in _NAMED_TREES), re.IGNORECASE)
# A western PCT's name gives its trees, its structure, then where it grows ("... tall open forest on lower slopes
# in the Pilliga Scrub", "... mainly in the Mulga Lands Bioregion"). Only the part before the place is read, as
# two bioregions are named after trees.
_PLACE = re.compile(r"\s(?:on|of|in|along|including|lining|fringing|mainly|with|from|between|near|the NSW)\s"
                    r"|\b(?:Brigalow Belt|Mulga Lands)\b")
# A name that gives no tree but says it's open country is treeless, whatever its class.
_TREELESS = re.compile(r"\b(?:grassland|herbfield|sedgeland|forbland|fen|bog|saltmarsh|marsh|meadow|lake|lagoon)s?\b",
                       re.IGNORECASE)
SVTM_NEAREST_M = 200.0  # as NVIS_NEAREST_M
SVTM_OUTSIDE = 65535  # the SVTM's no data, outside NSW
# A map's `at` gives a point it hands to the next map (outside its state) as this plus the next map's own number, so
# SVTM -> Queensland REs -> NVIS nest: an NVIS subgroup under both is 2 x _HANDED_OVER plus its number.
_HANDED_OVER = 100_000

# Queensland's Regional Ecosystems (REs). Each RE's description in the REDD names its canopy botanically, dominant
# species first: "Eucalyptus crebra +/- E. tereticornis, Corymbia tessellaris woodland on sedimentary rocks",
# "Acacia harpophylla open forest", "Semi-evergreen vine thicket with Brachychiton rupestris". A tree there is drawn
# from the families of the trees named, in equal shares (`qld_re_families`), as in NSW. The species named ahead of
# the formation ("woodland", "open forest") are its dominants; a description that leads with its formation ("Open
# forest with Eucalyptus acmenoides", "Low open woodland of Corymbia capricornia") names them after it, up to any
# understorey. Only the first sentence is read: later ones are the shrub and ground layers.
#
# By genus, where the genus settles it. A genus not here (Erythrophleum, Atalaya, Grevillea, Terminalia...) adds no
# share; a description naming none we know takes its broad vegetation group's family (QLD_BVG_FAMILY).
QLD_GENERA = {
    TEA_TREE: "Melaleuca Leptospermum Callistemon Kunzea Asteromyrtus Neofabricia "
              # Mangroves: low, dense crowns, as the SVTM's mangroves.
              "Avicennia Rhizophora Ceriops Bruguiera Aegiceras Excoecaria Sonneratia Lumnitzera Xylocarpus Osbornia",
    WATTLE: "Acacia Vachellia",  # brigalow, mulga, gidgee, lancewood, boree; Vachellia: prickly acacia
    CONIFER: "Callitris",  # cypress pine
    SHE_OAK: "Casuarina Allocasuarina",  # belah, river oak, coastal she-oak, black she-oak
    BANKSIA: "Banksia",
    RAINFOREST: "Araucaria Agathis",  # hoop and bunya pine, kauri: emergents of vine forest (as the SVTM's hoop pine)
    DRY_ROUGH: "Syncarpia",  # turpentine (as the SVTM's)
}
_QLD_GENUS = {g: family for family, names in QLD_GENERA.items() for g in names.split()}
# The eucalypts and their kin go by species (QLD_EUCALYPTS), else by genus: brush box is wet tall open forest (BVG
# 8a); an Angophora is a smooth apple or rusty gum; a Corymbia a bloodwood, with tessellated rough bark. The Herbarium
# now puts the ghost gums, yellowjackets and carbeen in Blakella (Queensland's species profiles, since 2024), though
# REDD 13.1 still writes Corymbia: a Blakella is read the same way, a smooth ghost gum unless named otherwise. A
# Eucalyptus we don't know takes its group's eucalypt family (in `qld_re_families`).
_QLD_EUCALYPT_GENERA = {"Lophostemon": WET, "Angophora": DRY_SMOOTH, "Corymbia": DRY_ROUGH, "Blakella": DRY_SMOOTH,
                        "Eucalyptus": None}
# Eucalypts (Eucalyptus, Corymbia, Blakella, Angophora, and the swamp boxes) by species epithet, where the bark or the
# forest decides: the REDD's 3,900 RE and vegetation-community descriptions (version 13.1) name 189 eucalypts, and
# these are 96% of the mentions, with a few from the BVGs' own descriptions; the rest (E. reducta, E. provecta, C.
# lamprophylla...) take their group's or genus's family, as one whose bark we couldn't confirm. Bark from EUCLID
# (CSIRO's eucalypt key, 4th edition) and the Herbarium's common names: ironbarks, boxes, stringybarks, mahoganies,
# peppermints, bloodwoods, yapunyahs and the woollybutts are rough; gums, ghost gums and spotted gums smooth. A box or
# woollybutt whose upper trunk is smooth is still rough at eye level, which is what is seen from the road.
QLD_EUCALYPTS = {
    DRY_ROUGH: (
        # Ironbarks
        "crebra drepanophylla melanophloia sideroxylon fibrosa siderophloia cullenii whitei granitica shirleyi "
        "exilipes decorticans dura melanoleuca staigeriana quadricostata xanthoclada "
        # Queensland yellowjacket: rough, tessellated
        "similis "
        # Boxes, coolibahs and black box (EUCLID: Cloncurry box has "a rough stocking of box bark")
        "moluccana populnea microcarpa albens melliodora conica quadrangulata pruinosa leucophylla microneura "
        "leptophleba brownii persistens normantonensis tectifica chlorophylla orgadophila coolabah microtheca "
        "largiflorens thozetiana ochrophloia woollsiana tardecidens "
        # Stringybarks, mahoganies, peppermints, messmates and tallowwoods
        "tetrodonta acmenoides portuensis carnea latisinensis helidonica mediocris eugenioides youmanii caliginosa "
        "laevopinea baileyana tindaliae resinifera pellita robusta cloeziana microcorys planchoniana exserta "
        "nova-anglica megasepala "
        # Woollybutts and Dawson gum: fibrous rough bark on the trunk
        "miniata chartaboma cambageana "
        # Bloodwoods (Corymbia, as any Corymbia not named here)
        "intermedia terminalis clarksoniana polycarpa pocillum erythrophloia setosa trachyphloia stockeri nesophila "
        "capricornia plena hylandii gummifera novoguinensis brachycarpa curtipes ferruginea xanthope "
        # Yellowjackets, and cabbage gum's tessellated stocking (Florabase: "bark rough, tessellated over lower part")
        "peltata leichhardtii confertiflora "
        # The rough-barked apples (Angophora)
        "floribunda subvelutina woodsiana melanoxylon"),
    DRY_SMOOTH: (
        # Gums, red gums and white gums
        "tereticornis camaldulensis platyphylla leucophloia propinqua major biturbinata punctata racemosa dealbata "
        "brassiana seeana blakelyi nobilis scoparia bancroftii amplifolia "
        # Spotted gums, ghost gums and the cabbage ghost gum (EUCLID: no rough bark on the trunk)
        "citriodora maculata henryi papuana aparrerinja bella dallachiana grandifolia blakei "
        # Moreton Bay ash (carbeen): a short tessellated stocking under a tall white trunk
        "tessellaris "
        # Angophora's smooth ones
        "leiocarpa costata"),
    # Tall wet-forest trees wherever they stand: flooded gum, blackbutt, Sydney blue gum, Dunn's white gum, New England
    # blackbutt, messmate, cadaghi.
    WET: "grandis pilularis saligna dunnii campanulata obliqua torelliana",
    # The swamp boxes (Lophostemon suaveolens, L. grandiflorus): trees of 5-15 m with flaky bark on wet ground, as the
    # SVTM's swamp turpentine.
    TEA_TREE: "suaveolens grandiflorus",
}
_QLD_EPITHET = {e: family for family, names in QLD_EUCALYPTS.items() for e in names.split()}
# Words that name a family without a genus: vine forest and thicket are rainforest; mallee is the multi-stemmed
# eucalypt (its eucalypts named with it are mallee too); mangroves are tea-tree.
_QLD_WORDS = (
    (RAINFOREST, r"vine[- ](?:forest|thicket|scrub|fern|forest/thicket)s?|rainforests?|vinelands?|"
                 r"fern (?:forest|thicket)s?"),
    (MALLEE, r"mallee"),
    (TEA_TREE, r"mangroves?"),
)
# A name: a genus ("Eucalyptus"), or its initial after the genus is named ("E.", or "C" in "Corymbia tessellaris, C
# intermedia"), then an epithet or "spp.".
_QLD_NAME = re.compile(r"\b(?P<genus>[A-Z][a-z]+|[A-Z]\.|[A-Z](?= [a-z]))\s+(?P<epithet>[a-z][a-z-]+|spp?\.?)")
_QLD_WORD = re.compile("|".join(rf"(?P<{family}>\b(?:{p})\b)" for family, p in _QLD_WORDS), re.IGNORECASE)
# Where the formation is named: the species before it are the dominants.
_QLD_FORMATION = re.compile(
    r"\b(?:woodlands?|forests?|thickets?|shrublands?|scrub|heaths?|heathlands?|open-heath|closed-heath|grasslands?|"
    r"sedgelands?|herblands?|forblands?|fernlands?|rushlands?|vinelands?|rainforests?|mallee|mangroves?|"
    r"dominates?|dominated)\b", re.IGNORECASE)
# Open country: a description that names no tree is treeless (as in the SVTM) if this comes before any formation.
_QLD_OPEN = re.compile(r"\b(?:grasslands?|sedgelands?|herblands?|forblands?|fernlands?|rushlands?|swamps?|lakes?|"
                       r"lagoons?|billabongs?|waterholes?|claypans?|saltpans?|mud ?flats?|bare|rock pavements?|"
                       r"sand blows?|springs?)\b", re.IGNORECASE)
# "+/-" just after the formation: the canopy's occasional species follow it.
_QLD_AND_MAYBE = re.compile(r"[^,.;]{0,40}?(?:\+/-|±)")
# The understorey, after which a name isn't the canopy's.
_QLD_UNDER = re.compile(r"\b(?:understor(?:e)?y|shrubs?|shrub layer|ground (?:layer|cover)|lower (?:tree )?layer|"
                        r"sub-?canopy|emergents?)\b", re.IGNORECASE)
# The end of the first sentence: a full stop and a capital, but not after a genus's initial ("E. crebra"), "spp.",
# "subsp.", "var.", "e.g." or "Mt.".
_QLD_SENTENCE = re.compile(r"(?<![A-Z])(?<!spp)(?<!subsp)(?<!\bsp)(?<!var)(?<!e\.g)(?<!Mt)\.\s+(?=[A-Z\[(])")
# "This vegetation community is now mapped as 2.5.19d. Mixed woodland ...": the trees come after it.
_QLD_NOW_MAPPED = re.compile(r"^\s*This (?:vegetation community|regional ecosystem|community|RE) (?:is now|has moved)\b"
                             r".*?\.(?=\s|$)\s*", re.IGNORECASE)
# The broad vegetation group (BVG, 1:1M) of a description that names no tree we know, by its number or by the group
# itself: from the groups' own descriptions in the State's lookup table (MapServer table 34). Groups not here
# (16d river beds, 24b Senna shrubland, 28d sand cays, 30-34 grassland and wetland, 35b saltpans) are untyped.
QLD_BVG_FAMILY = {
    **{n: RAINFOREST for n in range(1, 8)},  # vine forest and thicket
    "5d": WATTLE,  # Acacia celsa, A. mangium and A. polystachya forest over rainforest species
    8: WET,  # wet tall open forest: flooded gum, brush box, blackbutt
    9: DRY_ROUGH,  # stringybarks, mahoganies and bloodwoods on the coast and ranges
    "9b": DRY_SMOOTH,  # poplar gum
    10: DRY_SMOOTH,  # spotted gum
    11: DRY_ROUGH,  # mountain coolibah, ironbarks and boxes on basalt
    12: DRY_ROUGH,  # ironbarks and bloodwoods
    13: DRY_ROUGH,
    14: DRY_ROUGH,  # Darwin stringybark and bloodwoods
    15: DRY_ROUGH,  # stringybarks and boxes on the traprock and New England
    16: DRY_ROUGH,  # coolabah and black box on floodplains
    "16a": DRY_SMOOTH,  # river red gum and blue gum fringing streams
    17: DRY_ROUGH,  # poplar box and silver-leaved ironbark
    18: DRY_ROUGH,
    19: DRY_ROUGH,  # low boxes and bloodwoods over spinifex
    "19a": DRY_SMOOTH,  # snappy gum
    20: CONIFER,  # cypress pine
    21: TEA_TREE,  # paperbark
    22: TEA_TREE,
    23: WATTLE,  # mulga
    24: WATTLE,  # lancewood and bendee
    25: WATTLE,  # brigalow
    26: WATTLE,  # gidgee and blackwood
    27: WATTLE,  # boree, whitewood and beefwood: small, rounded crowns
    "28a": SHE_OAK,  # dune complexes, with coastal she-oak
    "28b": WATTLE,
    "28c": TEA_TREE,  # Asteromyrtus, Neofabricia, Melaleuca and woolly oak on sandplains
    "28e": TEA_TREE,  # swamp box and turpentine on rocky slopes
    29: TEA_TREE,  # heath, as the SVTM's heathlands
    "35a": TEA_TREE,  # mangroves
}
_QLD_UNTYPED_BVG = frozenset({"16d", "24b", "28d", "35b"})
QLD_RE_NEAREST_M = 200.0  # as NVIS_NEAREST_M
QLD_RE_OUTSIDE = 0  # the RE grid's no data, outside Queensland

ROUGH_EUCALYPTS = ("obliqua", "amygdalina", "ovata", "delegatensis", "sieberi", "nitida", "radiata", "dalrympleana")
WEEDS = {"PI": PINE, "CY": PINE, "WW": WILLOW}


@dataclass(frozen=True)
class Community:
    polygon: shapely.Geometry
    code: str  # TASVEG VEGCODE
    notable: str = ""  # NOTABLE_TR: the species of scattered trees, if mapped
    notable_name: str = ""  # NOTABLE_TD, its description
    weed: str = ""  # WEED_TYPE


def kind(code: str) -> str:
    """'woody', 'paddock', 'treeless', or '' for an unknown or missing code."""
    if code in WOODY or code in MIXED:
        return "woody"
    if code in TREELESS_MODIFIED:
        return "treeless"
    if code in PADDOCK:
        return "paddock"
    if len(code) == 3:
        if code[0] in "DWRNS":  # eucalypt, rainforest, non-eucalypt forest, scrub
            return "woody"
        if code[0] in TREELESS_GROUPS:
            return "treeless"
        if code[0] == "F":
            return "paddock"
    return ""


def _woody_family(code: str) -> str:
    if code in WOODY:
        return WOODY[code]
    if code in MIXED:
        return WET
    return {"D": DRY_SMOOTH, "W": WET, "R": RAINFOREST, "N": WATTLE, "S": TEA_TREE}.get(code[:1], DRY_SMOOTH)


def height_caps(codes: np.ndarray) -> np.ndarray:
    """The tallest a crown may be, by the community code it stands in: FOREST_HEIGHT_M in eucalypt forest,
    rainforest and plantations, OTHER_HEIGHT_M anywhere else (paddocks, towns, scrub, treeless, unmapped)."""
    codes = np.asarray(codes, dtype=object)
    forest = np.array([len(c) == 3 and (c[0] in "DWR" or c in PLANTATIONS) for c in codes], dtype=bool)
    return np.where(forest, FOREST_HEIGHT_M, OTHER_HEIGHT_M)


def notable_family(c: Community) -> str | None:
    if c.weed in WEEDS:
        return WEEDS[c.weed]
    if not c.notable:
        return None
    if c.notable in NOTABLE:
        return NOTABLE[c.notable]
    name = c.notable_name.lower()
    return DRY_ROUGH if any(s in name for s in ROUGH_EUCALYPTS) else DRY_SMOOTH


class VegetationMap:
    """Communities with a spatial index: which one each tree stands in, and the nearest woody one."""

    def __init__(self, communities: list[Community], attributions: tuple = ()):
        self.communities = list(communities)
        self.attributions = attributions  # the sources to credit (`providers.base.Attribution`s)
        self.kinds = np.array([kind(c.code) for c in self.communities], dtype=object)
        # Per community: its woody family (the eucalypt, in mixed forest), its understorey family in mixed
        # forest, and the family of the scattered trees it names.
        self.family = np.array([_woody_family(c.code) for c in self.communities], dtype=object)
        self.under = np.array([MIXED.get(c.code) for c in self.communities], dtype=object)
        self.named = np.array([notable_family(c) for c in self.communities], dtype=object)
        self._woody = np.flatnonzero(self.kinds == "woody")
        self._woody_tree = shapely.STRtree([self.communities[i].polygon for i in self._woody])

    def __len__(self) -> int:
        return len(self.communities)

    def at(self, xy: np.ndarray) -> np.ndarray:
        """The index of the community each point stands in, or -1 (the first where polygons overlap)."""
        out = np.full(len(xy), -1, dtype=np.int64)
        if not len(xy) or not len(self.communities):
            return out
        # Each polygon against an index of the points, not each point against the polygons: shapely prepares a
        # query's own geometry, and preparing a few hundred detailed polygons is what makes this fast.
        polys, pts = shapely.STRtree(shapely.points(xy)).query([c.polygon for c in self.communities],
                                                               predicate="intersects")
        order = np.lexsort((polys, pts))
        pts, polys = pts[order], polys[order]
        first = np.unique(pts, return_index=True)[1]
        out[pts[first]] = polys[first]
        return out

    def nearest_woody(self, xy: np.ndarray, max_m: float | None = None) -> np.ndarray:
        """The index of the nearest woody community to each point (within `max_m`, if given), or -1."""
        out = np.full(len(xy), -1, dtype=np.int64)
        if not len(xy) or not len(self._woody):
            return out
        pts, polys = self._woody_tree.query_nearest(shapely.points(xy), max_distance=max_m, all_matches=False)
        out[pts] = self._woody[polys]
        return out

    def codes(self, idx: np.ndarray) -> np.ndarray:
        return np.array([self.communities[i].code if i >= 0 else "" for i in idx], dtype=object)

    # What the scenery stage asks of any vegetation map (this and `NvisMap`).
    def families(self, xy: np.ndarray, height: np.ndarray, where: np.ndarray | None = None) -> np.ndarray:
        return families(xy, height, self, where)

    def keep_made_up(self, xy: np.ndarray, corridor: shapely.Geometry, rng: np.random.Generator, *,
                     mask_agreed: bool) -> np.ndarray:
        return keep_made_up(xy, self, corridor, rng, mask_agreed=mask_agreed)

    def height_caps(self, where: np.ndarray) -> np.ndarray:
        return height_caps(self.codes(where))

    def gardens(self, where: np.ndarray) -> np.ndarray:
        """Which trees stand in an urban area the map names no tree species for (`garden_trees`). Only TASVEG's map
        has this: the mainland's don't tell a town from a paddock."""
        urban = np.array([c.code == URBAN_CODE and n is None for c, n in zip(self.communities, self.named)], dtype=bool)
        return np.append(urban, False)[where]  # -1, not mapped, is the False at the end

    def ferns_per_ha(self, xy: np.ndarray) -> np.ndarray:
        """Tree ferns a hectare in the community each point stands in (`core.ferns`)."""
        return np.array([ferns.tasveg_per_ha(code) for code in self.codes(self.at(xy))], dtype=float)

    def wet_forest(self, xy: np.ndarray) -> np.ndarray:
        """Whether each point stands in wet forest or rainforest (`core.damp`)."""
        return np.array([damp.wet_tasveg(code) for code in self.codes(self.at(xy))], dtype=bool)


class NvisMap:
    """NVIS subgroups around one corridor (`providers.dcceew.nvis.Nvis`, loaded): each tree's family from the
    subgroup of its 100 m cell. It never removes a tree, and caps no heights: on the mainland every tree is
    made up, with a height drawn from its family."""

    def __init__(self, nvis, attributions: tuple = ()):
        self._nvis = nvis
        self.attributions = attributions
        cells = nvis.cells
        # Each untyped cell takes the subgroup of the nearest cell with trees, if one is within NVIS_NEAREST_M.
        woody = np.isin(cells, list(NVIS_SUBGROUPS))
        self._typed = cells.astype(np.int64)
        if woody.any() and not woody.all():
            dist, (ir, ic) = distance_transform_edt(~woody, return_indices=True)
            near = ~woody & (dist * nvis.cell_m <= NVIS_NEAREST_M)
            self._typed[near] = cells[ir[near], ic[near]]

    def __len__(self) -> int:
        """How many subgroups the corridor's cells hold (not counting no data, 0 and 99)."""
        return len(np.setdiff1d(np.unique(self._nvis.cells), [0, 99]))

    def at(self, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        return self._nvis.subgroups(xy[:, 0], xy[:, 1]) if len(xy) else np.zeros(0, dtype=np.int64)

    def codes(self, where: np.ndarray) -> np.ndarray:
        return np.array([f"MVS{int(n):02d}" for n in where], dtype=object)

    def ferns_per_ha(self, xy: np.ndarray) -> np.ndarray:
        """Tree ferns a hectare in each point's own cell (`core.ferns`): a cleared cell takes none from others."""
        return ferns.by_number(self.at(xy), ferns.NVIS_PER_HA)

    def wet_forest(self, xy: np.ndarray) -> np.ndarray:
        """Whether each point's own cell is wet forest or rainforest (`core.damp`)."""
        return np.isin(self.at(xy), list(damp.NVIS))

    def families(self, xy: np.ndarray, height: np.ndarray, where: np.ndarray | None = None) -> np.ndarray:
        """By the subgroup of each tree's cell, or for an untyped cell its nearest typed neighbour's."""
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        typed = self._nvis.sample(self._typed, xy[:, 0], xy[:, 1]) if len(xy) else np.zeros(0, dtype=np.int64)
        return np.array([NVIS_SUBGROUPS.get(int(n), DRY_SMOOTH) for n in typed], dtype=object)

    def keep_made_up(self, xy: np.ndarray, corridor, rng, *, mask_agreed: bool) -> np.ndarray:
        return np.ones(len(xy), dtype=bool)

    def height_caps(self, where: np.ndarray) -> np.ndarray:
        return np.full(len(where), FOREST_HEIGHT_M)


def svtm_families(pct) -> tuple[str, ...]:
    """The families a PCT's trees are drawn from, in equal shares (a family named twice gets two), or () for a
    PCT that says nothing about its trees. `pct` is a `providers.nsw.svtm.Pct`."""
    if pct.formation == "Rainforests":
        return (RAINFOREST,)
    wet = pct.formation.startswith("Wet Sclerophyll")
    head = _PLACE.split(pct.name, maxsplit=1)[0]
    named = tuple(WET if wet and m.lastgroup in (DRY_ROUGH, DRY_SMOOTH) else m.lastgroup
                  for m in _NAMED.finditer(head))
    if named or _TREELESS.search(head):
        return named
    base = _SVTM_CLASSES.get(pct.veg_class, _SVTM_FORMATIONS.get(pct.formation))
    return (base,) if base else ()


def qld_bvg_family(bvg: str) -> str | None:
    """The family of a broad vegetation group ("29b"), or None for an untyped or unknown one."""
    bvg = bvg.strip()
    number = "".join(ch for ch in bvg if ch.isdigit())
    if bvg in _QLD_UNTYPED_BVG or not number:
        return None
    return QLD_BVG_FAMILY.get(bvg, QLD_BVG_FAMILY.get(int(number)))


def _canopy_text(description: str) -> str:
    """The first sentence of a description, after any "This vegetation community is now mapped as ..."."""
    text = _QLD_NOW_MAPPED.sub("", description.strip())
    text = re.sub(r"\b([A-Z][a-z]+)-(?=[A-Z][a-z])", r"\1 spp. and ", text)  # "Corymbia-Melaleuca woodland"
    return _QLD_SENTENCE.split(text, maxsplit=1)[0]


def _named(text: str) -> list[tuple[int, str | None, str]]:
    """The trees `text` names, in order: (where, family, genus), with family None for a Eucalyptus of unknown bark
    and genus "" for a word ("vine forest"). Genera we don't know are left out, but still resolve their initials."""
    out, last = [], {}
    for m in _QLD_NAME.finditer(text):
        genus, epithet = m["genus"].rstrip("."), m["epithet"]
        if len(genus) == 1:
            genus = last.get(genus)
            if genus is None:
                continue
        else:
            last[genus[0]] = genus
        if genus in _QLD_GENUS:
            out.append((m.start(), _QLD_GENUS[genus], genus))
        elif genus in _QLD_EUCALYPT_GENERA:
            out.append((m.start(), _QLD_EPITHET.get(epithet, _QLD_EUCALYPT_GENERA[genus]), genus))
    out += [(m.start(), m.lastgroup, "") for m in _QLD_WORD.finditer(text)]
    return sorted(out, key=lambda t: t[0])


def qld_re_families(r) -> tuple[str, ...]:
    """The families an RE's trees are drawn from, in equal shares (a family named twice gets two), or () for a
    treeless RE, non-remnant land, a plantation or water. `r` is a `providers.qld.regional_ecosystems
    .RegionalEcosystem`: its dominant RE (`re1`), broad vegetation group (`bvg`) and description."""
    if not r.re1[:1].isdigit():
        return ()  # non-remnant, plantation, water, ocean, estuary, sand: the nearest RE's, or a paddock gum
    group = qld_bvg_family(r.bvg)
    text = _canopy_text(r.description)
    names = _named(text)
    form = _QLD_FORMATION.search(text)
    lead = [n for n in names if form is None or n[0] <= form.start()]
    if form is not None and (not lead or _QLD_AND_MAYBE.match(text, form.end())):
        # "Open forest with Eucalyptus acmenoides ...", or "Eucalyptus moluccana open forest +/- E. tereticornis": the
        # names after the formation count too, up to the understorey.
        under = _QLD_UNDER.search(text, form.end())
        lead += [n for n in names if n[0] > form.start() and (under is None or n[0] < under.start())]
    if not lead:
        open_ = _QLD_OPEN.search(text)
        treeless = open_ is not None and (form is None or open_.start() <= form.start())
        return () if treeless or group is None else (group,)
    mallee = any(family == MALLEE for _, family, _ in lead)
    # In wet tall open forest (BVG 8a-8d) a named eucalypt is wet forest, as in the SVTM's wet sclerophyll forest.
    wet = "".join(ch for ch in r.bvg if ch.isdigit()) == "8"
    eucalypt = group if group in (DRY_SMOOTH, DRY_ROUGH, WET) else DRY_SMOOTH
    out = []
    for _, family, genus in lead:
        if genus in _QLD_EUCALYPT_GENERA and genus != "Lophostemon":
            family = MALLEE if mallee else WET if wet else family or eucalypt
        out.append(family)
    return tuple(out)


def _unit_hash(xy: np.ndarray) -> np.ndarray:
    """A number in [0, 1) for each point, fixed by where it is: picks a tree's share without a generator."""
    return np.modf(np.abs(np.sin(xy[:, 0] * 12.9898 + xy[:, 1] * 78.233)) * 43758.5453)[0]


class _StateMap:
    """A state's vegetation map around one corridor, as numbered cells read in blocks with a halo (`Svtm`,
    `RegionalEcosystems`), each number drawing its trees from `shares[number]` (equal shares of a few families),
    with `next_map` (another map, or None) for any of the corridor outside the state. A cell whose number names no
    family (cleared land, treeless country) takes the number of the nearest typed cell within `nearest_m`; the
    blocks' halo lets that search see past their edges. Like NVIS it never removes a tree, and caps no heights."""

    _SIZE = 65536  # the grids are UInt16
    _ferns: dict = {}  # each number's tree ferns a hectare (`core.ferns`)
    _wet: frozenset = frozenset()  # the numbers that are wet forest or rainforest (`core.damp`)

    def __init__(self, reader, shares: dict, outside: int, counted: np.ndarray, nearest_m: float, next_map,
                 attributions: tuple):
        self._reader, self._next, self._shares, self._outside = reader, next_map, shares, outside
        typed = np.zeros(self._SIZE, dtype=bool)
        typed[[n for n, fams in shares.items() if fams]] = True
        self._typed = {}
        counts = np.zeros(self._SIZE, dtype=np.int64)
        for key, cells in reader.blocks.items():
            counts += np.bincount(cells.ravel(), minlength=self._SIZE)
            woody, out = typed[cells], cells.copy()
            if woody.any() and not woody.all():
                dist, (ir, ic) = distance_transform_edt(~woody, return_indices=True)
                near = ~woody & (cells != outside) & (dist * reader.cell_m <= nearest_m)
                out[near] = cells[ir[near], ic[near]]
            self._typed[key] = out
        self._count = int((counts[counted] > 0).sum())
        self._leaves = bool(counts[outside]) and next_map is not None  # the sea counts
        self._own, self._next_typed = attributions, False

    @property
    def attributions(self) -> tuple:
        """This map's, and the next map's once `families` has typed a tree by it."""
        return self._own + (self._next.attributions if self._next_typed else ())

    def __len__(self) -> int:
        """How many communities the corridor's cells hold (not counting cleared land), and the next map's if the
        corridor leaves the state."""
        return self._count + (len(self._next) if self._leaves else 0)

    def at(self, xy: np.ndarray) -> np.ndarray:
        """The number at each point; outside the state, _HANDED_OVER plus the next map's (or the outside value
        without one)."""
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        if not len(xy):
            return np.zeros(0, dtype=np.int64)
        where = self._reader.sample(self._reader.blocks, xy[:, 0], xy[:, 1])
        outside = where == self._outside
        if self._next is not None and outside.any():
            where[outside] = _HANDED_OVER + np.asarray(self._next.at(xy[outside]), dtype=np.int64)
        return where

    def _code(self, n: int) -> str:
        raise NotImplementedError

    def codes(self, where: np.ndarray) -> np.ndarray:
        """Each point's community code, or the next map's code where `at` handed it over ("" outside, without one)."""
        where = np.asarray(where, dtype=np.int64)
        out = np.array(["" if n == self._outside or n >= _HANDED_OVER else self._code(int(n)) for n in where],
                       dtype=object)
        handed = where >= _HANDED_OVER
        if self._next is not None and handed.any():
            out[handed] = self._next.codes(where[handed] - _HANDED_OVER)
        return out

    def families(self, xy: np.ndarray, height: np.ndarray, where: np.ndarray | None = None) -> np.ndarray:
        """By the number of each tree's cell (or for an untyped cell its nearest typed neighbour's), drawing among the
        families it names by a hash of the tree's position; outside the state, the next map's; a paddock gum where
        nothing is typed."""
        xy, height = np.asarray(xy, dtype=float).reshape(-1, 2), np.asarray(height, dtype=float)
        out = np.full(len(xy), DRY_SMOOTH, dtype=object)
        if not len(xy):
            return out
        n = self._reader.sample(self._typed, xy[:, 0], xy[:, 1])
        outside = n == self._outside
        if self._next is not None and outside.any():
            out[outside] = self._next.families(xy[outside], height[outside])
            self._next_typed = True
        u = _unit_hash(xy)
        for k in np.unique(n[~outside]):
            fams = self._shares.get(int(k), ())
            if fams:
                mine = np.flatnonzero(n == k)
                out[mine] = np.array(fams, dtype=object)[np.minimum((u[mine] * len(fams)).astype(int), len(fams) - 1)]
        return out

    def ferns_per_ha(self, xy: np.ndarray) -> np.ndarray:
        """Tree ferns a hectare in each point's own community, by the next map outside the state."""
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        if not len(xy):
            return np.zeros(0)
        n = self._reader.sample(self._reader.blocks, xy[:, 0], xy[:, 1])
        out, outside = ferns.by_number(n, self._ferns), n == self._outside
        if outside.any():
            out[outside] = self._next.ferns_per_ha(xy[outside]) if self._next is not None else 0.0
        return out

    def wet_forest(self, xy: np.ndarray) -> np.ndarray:
        """Whether each point's own community is wet forest or rainforest, by the next map outside the state."""
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        if not len(xy):
            return np.zeros(0, dtype=bool)
        n = self._reader.sample(self._reader.blocks, xy[:, 0], xy[:, 1])
        out, outside = np.isin(n, list(self._wet)), n == self._outside
        if outside.any():
            out[outside] = self._next.wet_forest(xy[outside]) if self._next is not None else False
        return out

    def keep_made_up(self, xy: np.ndarray, corridor, rng, *, mask_agreed: bool) -> np.ndarray:
        """Every made-up tree stays: the maps type trees, they don't place them."""
        return np.ones(len(xy), dtype=bool)

    def height_caps(self, where: np.ndarray) -> np.ndarray:
        return np.full(len(where), FOREST_HEIGHT_M)


class SvtmMap(_StateMap):
    """SVTM PCTs around one corridor (`providers.nsw.svtm.Svtm`, loaded with an `SVTM_NEAREST_M` halo), with
    `next_map` (Queensland's REs or NVIS, or None) for any of it outside NSW."""

    def __init__(self, svtm, next_map=None, attributions: tuple = ()):
        counted = np.ones(self._SIZE, dtype=bool)
        counted[[0, SVTM_OUTSIDE]] = False  # "Not classified", and outside NSW
        super().__init__(svtm, {n: svtm_families(p) for n, p in svtm.table.items()}, SVTM_OUTSIDE, counted,
                         SVTM_NEAREST_M, next_map, attributions)
        self._ferns = {n: ferns.svtm_per_ha(p) for n, p in svtm.table.items()}
        self._wet = frozenset(n for n, p in svtm.table.items() if damp.wet_svtm(p))

    def _code(self, n: int) -> str:
        return f"PCT{n}"


class QldReMap(_StateMap):
    """Queensland's Regional Ecosystems around one corridor (`providers.qld.regional_ecosystems.RegionalEcosystems`,
    loaded with a `QLD_RE_NEAREST_M` halo): each polygon's dominant RE gives its trees' families
    (`qld_re_families`), with `next_map` (NVIS, or None) for any of it outside Queensland. The REs are mapped to
    100 m, so they only type trees: where trees stand, and how many, is left as it was."""

    def __init__(self, res, next_map=None, attributions: tuple = ()):
        self._table = res.table
        counted = np.zeros(self._SIZE, dtype=bool)
        counted[[n for n, r in res.table.items() if r.re1[:1].isdigit()]] = True  # not non-remnant land or water
        super().__init__(res, {n: qld_re_families(r) for n, r in res.table.items()}, QLD_RE_OUTSIDE, counted,
                         QLD_RE_NEAREST_M, next_map, attributions)
        self._ferns = {n: ferns.qld_re_per_ha(r) for n, r in res.table.items()}
        self._wet = frozenset(n for n, r in res.table.items() if damp.wet_qld_re(r))

    def _code(self, n: int) -> str:
        r = self._table.get(n)
        return "" if r is None else f"RE{r.re1}" if r.re1[:1].isdigit() else r.re1


# A street tree's family from its species name (`street_family`): by genus, the first word of a botanical name, or by
# a word of a common name. Planted exotic broadleaves are BROADLEAF; natives take their bush family. Anything else,
# and no name at all (Hobart's layer has none), is STREET.
STREET_GENERA = {
    DRY_SMOOTH: "eucalyptus corymbia angophora",
    WATTLE: "acacia",
    TEA_TREE: "melaleuca callistemon leptospermum kunzea agonis",
    SHE_OAK: "allocasuarina casuarina",
    BANKSIA: "banksia",
    CONIFER: ("hesperocyparis thuja "
              "cupressus araucaria agathis afrocarpus sequoia sequoiadendron cedrus chamaecyparis podocarpus taxodium "
              "metasequoia callitris platycladus juniperus cupressocyparis xcupressocyparis"),
    PINE: "pinus",
    RAINFOREST: "nothofagus atherosperma",
    WILLOW: "salix",
    BROADLEAF: ("platanus pyrus prunus malus ulmus quercus acer fraxinus liquidambar tilia betula celtis zelkova "
                "gleditsia lophostemon tristaniopsis olea ginkgo magnolia lagerstroemia robinia jacaranda cercis "
                "sorbus crataegus populus pistacia koelreuteria carpinus fagus aesculus liriodendron ficus "
                "brachychiton schinus syzygium waterhousea elaeocarpus cupaniopsis harpullia harpulia hymenosporum "
                "buckinghamia xanthostemon pittosporum sapium triadica flindersia glochidion backhousia "
                "harpephyllum caesalpinia stenocarpus acmena koelreutaria cinnamomum "
                "castanospermum hibiscus auranticarpa lagunaria melia murraya persea toona nyssa michelia "
                "sophora styphnolobium ailanthus morus geijera citharexylum viburnum photinia citrus cotoneaster "
                "waterhousia syzigium peltophorum delonix melicope alectryon tabebuia caesalpininia plumeria "
                "rhodosphaera grevillea tipuana metrosideros diploglottis cassia "
                "alphitonia spathodea acronychia lepiderema synoum nerium "
                "erythrina citharexylum ceratonia calodendrum macadamia notelaea laurus hakea "
                "arbutus ligustrum euonymus coprosma eriobotrya alnus syncarpia "
                "schefflera bauhinia tibouchina mangifera macaranga guioa terminalia"),
}
STREET_COMMON = {
    DRY_SMOOTH: "gum eucalypt eucalyptus ironbark peppermint stringybark",
    WATTLE: "wattle",
    BLACKWOOD: "blackwood",
    TEA_TREE: "paperbark bottlebrush teatree tea-tree",
    SHE_OAK: "she-oak sheoak",
    BANKSIA: "banksia",
    CONIFER: "cypress cedar redwood",
    PINE: "pine",
    WILLOW: "willow",
    BROADLEAF: ("plane pear cherry plum apple elm oak maple ash liquidambar sweetgum linden lime birch hackberry "
                "olive ginkgo magnolia crepe crabapple rowan hawthorn poplar pistachio hornbeam beech chestnut evergreen"),
}
_GENUS = {g: family for family, names in STREET_GENERA.items() for g in names.split()}
_COMMON = {w: family for family, names in STREET_COMMON.items() for w in names.split()}


def street_family(name: str | None) -> str:
    """A street tree's family from its species, botanical ("Platanus x acerifolia") or common ("London plane");
    STREET where it's unknown."""
    words = re.findall(r"[a-z][a-z\-]*", str(name or "").lower())
    if not words:
        return STREET
    family = _GENUS.get(words[0])
    if family is None:  # "London plane", "Manchurian pear": the last word names the tree
        family = next((_COMMON[w] for w in reversed(words) if w in _COMMON), STREET)
    return DECIDUOUS if family == BROADLEAF and turns(name) else family


# Of the planted broadleaves, those that lose their leaves in winter after turning. Left out: jacaranda, which drops
# its leaves in spring without turning, and the deciduous conifers (swamp cypress, dawn redwood), drawn as conifers.
DECIDUOUS_GENERA = frozenset(
    "platanus pyrus prunus malus ulmus quercus acer fraxinus liquidambar tilia betula celtis zelkova gleditsia ginkgo "
    "lagerstroemia robinia cercis sorbus crataegus populus pistacia koelreuteria koelreutaria carpinus fagus aesculus "
    "liriodendron sapium triadica melia toona nyssa sophora styphnolobium ailanthus morus".split())
DECIDUOUS_COMMON = frozenset(
    "plane pear cherry plum apple elm oak maple ash liquidambar sweetgum linden lime birch hackberry ginkgo crepe "
    "crabapple rowan hawthorn poplar pistachio hornbeam beech chestnut".split())
# Evergreen (or, for the Chinese elm, mostly so here) species of those genera, and common names that only look like one
# of theirs (the silky oak is a grevillea).
EVERGREEN_NAMES = ("quercus ilex", "quercus suber", "quercus virginiana", "fraxinus griffithii", "ulmus parvifolia",
                   "prunus laurocerasus", "prunus lusitanica", "holm oak", "holly oak", "cork oak", "live oak",
                   "silky oak", "evergreen ash", "chinese elm")


def turns(name: str | None) -> bool:
    """Whether a street tree of this name, botanical or common, turns in autumn."""
    words = re.findall(r"[a-z][a-z\-]*", str(name or "").lower())
    if not words or any(n in " ".join(words) for n in EVERGREEN_NAMES):
        return False
    if words[0] in _GENUS:
        return words[0] in DECIDUOUS_GENERA
    return next((w in DECIDUOUS_COMMON for w in reversed(words) if w in _COMMON), False)


# Which look a named street tree takes (`street_look`), by genus, then by the words of a common name. Only trees whose
# outline is unlike the general street crowns are here; two misspellings are the councils' own.
_LOOK_GENERA = {
    # Bangalow, queen, foxtail, royal, kentia, coconut, golden cane, fishtail...
    PALM_FEATHER: ("archontophoenix syagrus arecastrum wodyetia roystonea howea cocos cocus ptychosperma dypsis "
                   "chrysalidocarpus caryota hyophorbe carpentaria adonidia veitchia dictyosperma euterpe normanbya "
                   "arecaceae"),  # the family, for a palm named no further
    PALM_FAN: "livistona washingtonia trachycarpus sabal brahea bismarckia chamaerops corypha licuala",
    PALM_DATE: "phoenix butia jubaea",
    NORFOLK_PINE: "araucaria",  # Norfolk Island, Cook, hoop and bunya pines
    PLANE: "platanus",
    FIG: "ficus",
    UPRIGHT: "pyrus populus",  # street pears and poplars, half as wide as they're tall
    JACARANDA: "jacaranda",
    POINCIANA: "delonix peltophorum caesalpinia caesalpininia tipuana albizia cassia",
    STREET_SHE_OAK: "casuarina allocasuarina",
}
_LOOK_COMMON = {
    PALM_FEATHER: "palm",  # any palm that isn't one of those below
    NORFOLK_PINE: "norfolk hoop bunya araucaria",
    PLANE: "plane",
    FIG: "fig",
    UPRIGHT: "pear poplar",
    JACARANDA: "jacaranda",
    POINCIANA: "poinciana tipu",
    STREET_SHE_OAK: "she-oak sheoak casuarina",
}
_LOOK_GENUS = {g: look for look, names in _LOOK_GENERA.items() for g in names.split()}
_LOOK_WORD = {w: look for look, names in _LOOK_COMMON.items() for w in names.split()}
# Date palms no bigger than a feather palm, thin in the trunk (dwarf, Senegal and cliff date palms).
_SLENDER_DATES = ("roebelenii", "roebelinii", "reclinata", "rupicola")
_FAN_PALMS = ("fan palm", "cabbage tree palm", "cabbage palm", "cotton palm")
_NOT_PALMS = ("sago palm", "palm lily")  # a cycad and a cordyline


def street_look(name: str | None) -> str:
    """The family a council's street tree is drawn by. A palm, an araucaria, a plane, a fig, a jacaranda and the like has a
    look of its own, the other planted broadleaves are shade trees (those that turn) or evergreens, and gums, wattles,
    bottlebrushes and conifers stay as `street_family` has them. So does every tree without a species: one of
    unknown species, and one its council calls only "unnamed"."""
    words = re.findall(r"[a-z][a-z\-]*", str(name or "").lower())
    if not words or "unnamed" in words:
        return street_family(name)
    text = " ".join(words)
    if (look := _LOOK_GENUS.get(words[0])) is not None:
        return PALM_FEATHER if look == PALM_DATE and any(w in words for w in _SLENDER_DATES) else look
    family = street_family(name)
    if words[0] not in _GENUS and not any(n in text for n in _NOT_PALMS):  # a common name
        if any(n in text for n in _FAN_PALMS):
            return PALM_FAN
        if "date palm" in text:
            return PALM_DATE
        if (look := next((_LOOK_WORD[w] for w in words if w in _LOOK_WORD), None)) is not None:
            return look
    return {DECIDUOUS: SHADE_TREE, BROADLEAF: EVERGREEN}.get(family, family)


def garden_trees(urban: np.ndarray, families: np.ndarray, height: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Which trees are drawn as deciduous garden trees: GARDEN_DECIDUOUS_SHARE of those up to GARDEN_MAX_M in a town
    (`urban`, from `VegetationMap.gardens`) that would otherwise be a eucalypt. One draw a tree, whatever it is, so the
    choice at one tree never depends on the others."""
    chosen = rng.random(len(urban)) < GARDEN_DECIDUOUS_SHARE
    return chosen & np.asarray(urban, bool) & np.isin(np.asarray(families, dtype=str), (DRY_SMOOTH, DRY_ROUGH, WET)) & (
        np.asarray(height, dtype=float) <= GARDEN_MAX_M)


def made_up_heights(families: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A height for each made-up tree from its family's range (`HEIGHT_M`)."""
    families = np.asarray(families, dtype=object)
    out = np.empty(len(families))
    for family in sorted(set(families.tolist())):
        mine = families == family
        mean, spread, lo, hi = HEIGHT_M[family]
        out[mine] = np.clip(rng.normal(mean, spread, int(mine.sum())), lo, hi)
    return out


def _local_tallest(xy: np.ndarray, height: np.ndarray, reach_m: float, cell_m: float = 10.0) -> np.ndarray:
    """The tallest crown within about `reach_m` of each tree, on a `cell_m` grid."""
    if not len(xy):
        return np.zeros(0)
    ij = np.floor((xy - xy.min(axis=0)) / cell_m).astype(np.int64)
    grid = np.zeros(tuple(ij.max(axis=0) + 1))
    np.maximum.at(grid, (ij[:, 0], ij[:, 1]), height)
    r = int(np.ceil(reach_m / cell_m))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    grid = maximum_filter(grid, footprint=(xx ** 2 + yy ** 2) <= r * r, mode="constant")
    return grid[ij[:, 0], ij[:, 1]]


def families(xy: np.ndarray, height: np.ndarray, vmap: VegetationMap, where: np.ndarray | None = None) -> np.ndarray:
    """A family (see module docstring) for every tree. `where` is `vmap.at(xy)`, if the caller has it already."""
    xy, height = np.asarray(xy, dtype=float).reshape(-1, 2), np.asarray(height, dtype=float)
    out = np.full(len(xy), DRY_SMOOTH, dtype=object)
    if not len(xy) or not len(vmap):
        return out
    where = vmap.at(xy) if where is None else where
    k = np.where(where >= 0, vmap.kinds[np.maximum(where, 0)], "")
    over = height >= MIXED_SPLIT * _local_tallest(xy, height, MIXED_REACH_M)

    def take(trees: np.ndarray, comm: np.ndarray) -> None:
        """Trees `trees` take the woody family of communities `comm`, the understorey's if they're low."""
        fam = vmap.family[comm].copy()
        low = (vmap.under[comm] != None) & ~over[trees]  # noqa: E711 - elementwise on an object array
        fam[low] = vmap.under[comm][low]
        out[trees] = fam

    woody = np.flatnonzero(k == "woody")
    take(woody, where[woody])
    paddock = np.flatnonzero(k == "paddock")
    named = vmap.named[where[paddock]]
    has = named != None  # noqa: E711
    out[paddock[has]] = named[has]
    rest = paddock[~has]
    near = vmap.nearest_woody(xy[rest], PADDOCK_REACH_M)
    take(rest[near >= 0], near[near >= 0])
    # Treeless, or not mapped at all (the sea's edge, a gap between polygons): the woody side of a nearby edge,
    # else a low crown is an emergent shrub, else the nearest woody community's family.
    other = np.flatnonzero((k != "woody") & (k != "paddock"))
    near = vmap.nearest_woody(xy[other], EDGE_M)
    take(other[near >= 0], near[near >= 0])
    other = other[near < 0]
    shrub = (k[other] == "treeless") & (height[other] < EMERGENT_SHRUB_M)
    out[other[shrub]] = TEA_TREE
    other = other[~shrub]
    near = vmap.nearest_woody(xy[other])
    take(other[near >= 0], near[near >= 0])
    return out


def keep_made_up(xy: np.ndarray, vmap: VegetationMap, corridor: shapely.Geometry, rng: np.random.Generator, *,
                 mask_agreed: bool) -> np.ndarray:
    """Which made-up trees to keep: none in treeless communities, and in paddocks and towns no more than the
    map's own scattered-tree cover. Where the map names scattered trees (`NOTABLE_TR`), up to
    PADDOCK_TREES_PER_HA stay. Elsewhere in those codes a sparse scatter stays only where a second source
    (`mask_agreed`: the Meta/WRI canopy mask) agreed with WorldCover, else none."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    keep = np.ones(len(xy), dtype=bool)
    if not len(xy) or not len(vmap):
        return keep
    where = vmap.at(xy)
    for i in np.unique(where[where >= 0]):
        k = vmap.kinds[i]
        inside = np.flatnonzero(where == i)
        if k == "treeless":
            keep[inside] = False
        elif k == "paddock" and vmap.communities[i].code in ("FAL", "FUR", "FUM"):
            c = vmap.communities[i]
            if not (c.notable or mask_agreed):
                keep[inside] = False
                continue
            cap = int(round(PADDOCK_TREES_PER_HA * c.polygon.intersection(corridor).area / 10_000.0))
            if len(inside) > cap:
                keep[rng.choice(inside, len(inside) - cap, replace=False)] = False
    return keep


def counts(values: np.ndarray) -> dict[str, int]:
    u, n = np.unique(np.asarray(values, dtype=str), return_counts=True)
    return {str(k) or "(none)": int(v) for k, v in sorted(zip(u, n), key=lambda kv: -kv[1])}
