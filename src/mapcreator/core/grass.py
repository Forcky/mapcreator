"""Ground classes: what covers the ground beside the road, from a vegetation map, and how Custom Shaders Patch's
Grass FX draws it.

Each class is a terrain material with its own ground texture (`textures.GROUND_COVERS`), and a Grass FX
configuration assigned by material (`[GRASS_FX_ADJUSTMENT_n] MATERIALS =`), the way most of CSP's shipped track
configs vary their grass. It works on CSP 0.2.11, and the ground's colour changes by class even where no grass is
drawn: Grass FX takes each blade's colour from the ground under it.

| Class | Material | Grass FX |
|---|---|---|
| Mown verge (the 2 m strip); saltmarsh, cushion moor and other short herbland | `grass`; `terrain_short` | A |
| Pasture and towns, and any gap in the map | `terrain` (today's, `ground`) | base `[GRASS_FX]`: CSP's defaults |
| Native tussock grassland | `terrain_tussock` | B |
| Grassy dry woodland | `terrain_woodland` | B at half weight: sparse tussock |
| Buttongrass moorland, sedgeland; wetland | `terrain_moor`; `terrain_wet` | C (wetland on its own darker ground) |
| Bracken fernland; regrowth, weeds and easements | `terrain_bracken`; `terrain_rough` | D; D at 0.6 |
| Forest, plantation, rainforest scrub | `terrain_forest` | none |
| Heath and scrub (TASVEG's other `S**`), as the mainland's heath below | `terrain_heath` | C |
| Forest seen from afar | `terrain_canopy` | none |
| Sand, mud, rock, water | `terrain_bare` | none |
| Beaches and other mapped sand, everywhere in Australia (not from the map: `core.sand`) | `terrain_sand` | none |
| A cut batter above the road (not from the map) | `terrain_cut` | none |
| Low bush in New Zealand (its height is measured: `GroundMap.growth`) | `terrain_bush` | none |
| A city centre, everywhere in Australia (not from the map: `core.paved`) | `terrain_paved` | none |
| Streets, driveways, tracks and car parks beside the road, likewise (`core.streets`) | `terrain_street`, `terrain_gravel` | none |

- Only four extra configurations exist ("only up to a D config is possible atm", CSP's Grass FX docs), so wetland
  shares C with moorland, and its own ground tells them apart.
- Forest more than CANOPY_FROM_M from the road is drawn dark canopy green, not leaf litter: out there made-up
  trees thin to a quarter of the cover and fewer (`scenery.TREE_BANDS`), and none stand past the scenery reach,
  so litter-brown ground would show as bare brown hills. The change wanders in and out over CANOPY_BLEND_M, in
  long waves.
- Under the verge's mown strip the class is always A. The skirt beyond it takes the class of the ground it
  stands on (`mesh.terrain_meshes(fold_skirt=True)`), so in forest only the verge is mown grass.
- Pasture and towns are as on a track without the pack: the `terrain` material and texture, and CSP's default
  grass (no shape keys, no atlas pieces). That's where the pack changed the look least and cost the most frame
  rate (in game, 9 Nov 2026: Grasstree Hill 5.4% slower, most of it on pasture), so it gives way there.
- Class edges are warped by up to EDGE_DITHER_M or more in smooth waves (`warped`), so a mapped block's straight
  edge breaks up instead of drawing a ruled line across a paddock. Over the terrain's triangles the class map is
  then tidied (`classmap.tidy`): an 8 m majority, then regions under 100 m^2 merged into their neighbours.
- Steep ground cut into the hill above the road, within 25 m of it, is a cut batter (`classmap.cut_batters`):
  bare earth, no grass, its texture laid up the face. Fills below the road keep their class.
- Without a vegetation map (a mainland worker without the NVIS mirror, or a failed fetch), none of this applies:
  the terrain is one `terrain` material and Grass FX keeps today's defaults.

Tasmania's classes come from TASVEG 5.0 community codes (`TASVEG`), as tree families do (`core.species`). The
mainland's come from NVIS, ABARES' land use and WorldCover (`core.landcover`), and add thirteen classes of their own:

| Class | Material | Grass FX (its look) |
|---|---|---|
| Spinifex (hummock grassland); spinifex under trees | `terrain_hummock`; `terrain_hummock_w` | C; C at 0.5 (arid) |
| Saltbush and bluebush; under trees | `terrain_chenopod`; `terrain_chenopod_w` | D; D at 0.5 (arid and temperate) |
| Red mallee scrub, and forest in the arid look | `terrain_scrub_red` | none |
| Mulga: red-soil woodland with sparse tussock | `terrain_mulga` | B at 0.4 (arid) |
| Red sand, rock, claypan; salt pans | `terrain_bare_red`; `terrain_salt` | none |
| Paddocks where the grass is straw, and in the arid and savanna looks | `terrain_pasture_dry` | base `[GRASS_FX]`, as pasture |
| Cropping (stubble; also Tasmania's stubble and cereals) | `terrain_crop` | none |
| A leafy green crop (Tasmania's, by its land use map) | `terrain_crop_green` | none |
| Heath (also Tasmania's, above) | `terrain_heath` | C (temperate, Tasmania's heath) |
| Alpine herbfield, snow grass and heath, at or above 1,300 m | `terrain_alpine` | B at 0.6 (temperate) |
| Tropical savanna: eucalypts over tall cured grass | `terrain_savanna` | B (savanna) |

A track has one of the looks in `LOOKS`, each with configurations of its own and one of five atlases
(`grassfx.LAYOUTS`), since CSP allows only four of each a track:

- Tasmania's, its heath growing buttongrass; and Tasmania's heath, where heath outweighs moorland near a Tasmanian
  road, with the temperate look's heath shrubs in place of buttongrass.
- The temperate mainland's, with heath shrubs in place of buttongrass and saltbush in D in place of bracken, where
  regrowth takes sparse tussock (B at 0.6).
- Those three again, with their verges, paddocks and loose roads' grass fading or straw, as the grass is there in
  midsummer (`cured`; with a date in the game, as in that month: `core.grass_year`), and the mainland's once more for
  the dry climates. Towns keep greener lawns, and a road mostly in town a greener verge (`in_town`).
- The arid look, on red ground with a dry verge and red loose roads, with spinifex in C and saltbush in D, where
  wetland and regrowth take the base configuration and a cut batter is red rock (`ground_cut_red`).
- The tropical savanna's, in the dry season, with tall straw grass in B, spinifex in C, wetland in D and a straw verge
  (`core.savanna`).

Grass FX keys (`grass_fx`) are only those CSP documents (cup.acstuff.club/docs/csp/tracks/grass-fx) or names in
its changelogs, each as used in CSP's own shipped track configs (acc-extension-config, commit 433c553, 3 Nov
2026). Every number is a starting point, to tune in game with CSP's Grass FX debug app (`docs/known-issues.md`).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace

import numpy as np
import shapely

from mapcreator.core import grassfx, in_parts, scenery

PASTURE, SHORT, TUSSOCK, WOODLAND, MOOR, WET = "pasture", "short", "tussock", "woodland", "moor", "wet"
BRACKEN, ROUGH, FOREST, CANOPY, BARE, UNKNOWN = "bracken", "rough", "forest", "canopy", "bare", "unknown"
CUT = "cut"  # a cut batter beside the road: bare earth, whatever the map says (`classmap.cut_batters`)
# The mainland's own (`core.landcover`): spinifex and saltbush, open and under trees; red scrub (mallee, and forest in
# the arid look); mulga; red bare ground; salt pans; dry pasture; cropping; heath; alpine.
HUMMOCK, HUMMOCK_W, CHENOPOD, CHENOPOD_W = "hummock", "hummock_wooded", "chenopod", "chenopod_wooded"
SCRUB_RED, MULGA, BARE_RED, SALT = "scrub_red", "mulga", "bare_red", "salt"
PASTURE_DRY, CROP, HEATH, ALPINE = "pasture_dry", "crop", "heath", "alpine"
CROP_GREEN = "crop_green"  # a leafy crop, from a land use map (`core.farm_rows`)
SAVANNA = "savanna"  # eucalypts over tall grass in the tropical north (`core.savanna`)
PAVED = "paved"  # a city centre's forecourts, lanes and car parks, by how much of it is under roofs (`core.paved`)

STREET, GRAVEL = "street", "gravel"  # the streets, driveways and car parks beside the road, whatever the map says
OVAL, COURT = "oval", "court"  # and the sports grounds: mown green grass, and painted courts (`core.sports_grounds`)
# Low bush growing back, from outside, where its height is measured (`GroundMap.growth`).
BUSH = "bush"
SAND = "sand"  # beaches, golf bunkers and other bare sand, where mapped (`core.sand`)


@dataclass(frozen=True)
class GroundClass:
    key: str
    material: str
    texture: str  # `textures.LIBRARY` name
    # Ends its terrain meshes' names: `1GRASS_T012P`. One capital letter never spells a surface KEY, and nor does the
    # two of a class that came when all the letters were taken.
    letter: str
    config: str | None  # its Grass FX configuration: "" the base [GRASS_FX], "A" to "D", None for no grass
    weight: float = 1.0  # the configuration's share (MAP = X, weight); the rest is the base configuration
    tile_m: float = 16.0  # metres per repeat of its texture

    @property
    def warp(self) -> bool:
        """Whether its texture coordinates are warped (`mesh.warped_uv`): where grass grows, so the repeat doesn't
        line tussocks up in rows across an open plain (Lyell Highway's moorland, in game, 9 Nov 2026) or a paddock.
        Not where none grows: warped coordinates deflate worse, about 3 MB more in each of Lyell Highway's KN5s for
        all of its ground."""
        return self.config is not None


CLASSES = (
    GroundClass(PASTURE, "terrain", "ground", "P", ""),
    GroundClass(SHORT, "terrain_short", "ground_short", "S", "A"),
    GroundClass(TUSSOCK, "terrain_tussock", "ground_tussock", "T", "B"),
    GroundClass(WOODLAND, "terrain_woodland", "ground_woodland", "G", "B", 0.5),
    GroundClass(MOOR, "terrain_moor", "ground_moor", "M", "C"),
    GroundClass(WET, "terrain_wet", "ground_wet", "W", "C"),
    GroundClass(BRACKEN, "terrain_bracken", "ground_bracken", "B", "D"),
    GroundClass(ROUGH, "terrain_rough", "ground_rough", "R", "D", 0.6),
    GroundClass(FOREST, "terrain_forest", "ground_forest", "F", None),
    GroundClass(CANOPY, "terrain_canopy", "ground_canopy", "K", None),
    GroundClass(BARE, "terrain_bare", "ground_bare", "X", None),
    # Not from the map: steep ground cut into the hill above the road (`classmap.cut_batters`). Its texture
    # coordinates run along the road and up the face (`classmap.road_uv`), not in plan.
    GroundClass(CUT, "terrain_cut", "ground_cut", "C", None),
    # The mainland's (`core.landcover`), after Tasmania's so a Tasmanian track's materials keep their order. Each
    # class's configuration here is the one its look gives it (`LOOKS`): spinifex and saltbush only occur in the arid
    # look, heath and alpine only in the temperate one, saltbush in both. Wooded spinifex and saltbush share the open
    # forms' ground.
    GroundClass(HUMMOCK, "terrain_hummock", "ground_hummock", "H", "C"),
    GroundClass(HUMMOCK_W, "terrain_hummock_w", "ground_hummock", "A", "C", 0.5),
    # Saltbush, bluebush and samphire: one class (NVIS 31, 39 and 93 together), so samphire grows the saltbush mounds
    # too; the atlas has no succulent piece.
    GroundClass(CHENOPOD, "terrain_chenopod", "ground_chenopod", "Q", "D"),
    GroundClass(CHENOPOD_W, "terrain_chenopod_w", "ground_chenopod", "D", "D", 0.5),
    GroundClass(SCRUB_RED, "terrain_scrub_red", "ground_scrub_red", "U", None),
    GroundClass(MULGA, "terrain_mulga", "ground_mulga", "V", "B", 0.4),
    GroundClass(BARE_RED, "terrain_bare_red", "ground_bare_red", "E", None),
    GroundClass(SALT, "terrain_salt", "ground_salt", "J", None),
    # Cleared grazing land in the arid look: the base configuration, as pasture, on straw ground that passes little
    # of CSP's default mask, so it grows few blades.
    GroundClass(PASTURE_DRY, "terrain_pasture_dry", "ground_pasture_dry", "L", ""),
    # Stubble about 0.2 m high: a ground texture only (no rows: no open source gives a paddock's direction).
    GroundClass(CROP, "terrain_crop", "ground_crop", "N", None),
    GroundClass(HEATH, "terrain_heath", "ground_heath", "O", "C"),
    GroundClass(ALPINE, "terrain_alpine", "ground_alpine", "Z", "B", 0.6),
    GroundClass(SAVANNA, "terrain_savanna", "ground_savanna", "Y", "B"),
    GroundClass(CROP_GREEN, "terrain_crop_green", "ground_crop_green", "I", None),
    GroundClass(PAVED, "terrain_paved", "ground_paved", "PV", None),
    GroundClass(STREET, "terrain_street", "ground_street", "ST", None),
    GroundClass(GRAVEL, "terrain_gravel", "ground_gravel", "GV", None),
    GroundClass(OVAL, "terrain_oval", "ground_oval", "OV", "A"),
    GroundClass(COURT, "terrain_court", "ground_court", "CT", None),
    GroundClass(SAND, "terrain_sand", "ground_sand", "SD", None),
    GroundClass(BUSH, "terrain_bush", "ground_bush", "BU", None, tile_m=32.0),
)
# A point no area of the map holds (a gap between polygons) is drawn as pasture: today's ground.
BY_KEY = {**{c.key: c for c in CLASSES}, UNKNOWN: CLASSES[0]}
BY_MATERIAL = {c.material: c for c in CLASSES}
CUT_MATERIAL = BY_KEY[CUT].material
LAID = tuple(BY_KEY[k].material for k in (PAVED, STREET, GRAVEL))  # not on a bank (`classmap.too_steep`)
DRAPED = (BY_KEY[BUSH].material,)  # its texture is the outside of what grows there, on a slope as on the level
# What `mesh.terrain_meshes` needs for each material: its mesh-name letter, its texture's repeat in metres, and
# whether that's warped.
MESHES = {c.material: (c.letter, c.tile_m, c.warp) for c in CLASSES}
# Materials that only exist with a vegetation map: one of these in a track means it has the grass pack.
PACK_MATERIALS = tuple(c.material for c in CLASSES if c.material != "terrain")
# The mown verge strip and a single-lane gravel or dirt road's grass strip: configuration A wherever the pack is on.
VERGE_MATERIALS = ("grass", "gravel_narrow", "dirt_narrow")
CANOPY_FROM_M = scenery.NEAR_M  # 250 m: where made-up trees thin to their far bands
CANOPY_BLEND_M = 60.0
# Scrub whose height is measured (`GroundMap.growth`) is under bush where what grows there stands
# this high within 7 m: grass and tussock stand lower. From BUSH_FROM_M out it's drawn as its own leaves (`BUSH`), under
# the bushes that stand on it (`core.shrubs`).
BUSH_M = 0.8
BUSH_FROM_M, BUSH_BLEND_M = 14.0, 8.0
# A triangle takes the class of a point up to this far from its centre near the road, moved in smooth waves of where
# it is (`warped`), so a class's edge is ragged over about twice this. Further out it grows with the terrain's
# lattice (4 m near the road, 32 m far out), up to five times as much.
EDGE_DITHER_M = 6.0
WATER_CODES = frozenset({"OAQ"})  # TASVEG's water, among the bare ground below
TOWN_CODES = frozenset({"FUR"})  # TASVEG's urban areas, among the pasture below
WATER_SHALLOWS_M = 12.0
WATER_STRIP_M = 40.0  # how far beside the track's water the map's own gives way to the land's class

# TASVEG 5.0 VEGCODEs by class (157 codes, labels from theLIST's REST renderer). Codes not named here go by their
# group's first letter (`tasveg_class`).
_TASVEG = {
    # Agricultural land, pasture with native canopy, extra-urban miscellaneous, urban areas: today's ground.
    PASTURE: "FAL FAC FUM FUR",
    # Saltmarsh, succulent saline herbland, sphagnum peatland, cushion moorland, rookery halophytic herbland.
    SHORT: "AUS ASS ASP HCM SRH",
    # Poa, Themeda and lowland grassland, grassy sedgeland, coastal grass and herbfield, rockplate grassland,
    # marram grass, highland grassy sedgeland.
    TUSSOCK: "GPL GPH GTL GCL GSL GHC GRP FMG MGH",
    # Buttongrass moorland (eastern, pure, emergent shrubs, undifferentiated, western, sparse on slopes),
    # Diplarrena and Restionaceae rushland, western lowland sedgeland, alpine sedgeland, heath and vegetation.
    MOOR: "MBE MBP MBS MBU MBW MBR MDS MRR MSW HSE HSW HHE HHW HCH HUE",
    WET: "ASF ARS AWU FSM AHF AHL AHS",  # sedgeland and rushland, wetland, spartina marsh, aquatic herbland
    BRACKEN: "FPF",  # Pteridium esculentum fernland
    ROUGH: "FRG FWU FPE",  # regenerating cleared land, weed infestation, permanent easements
    WOODLAND: "DVG DMW DGW",  # E. viminalis grassy forest and woodland, Midlands woodland, E. gunnii woodland
    # Plantations, and Leptospermum with rainforest scrub: closed tall scrub, as the rainforest group's own.
    FOREST: "FPS FPH FPU SRF",
    BARE: "OSM ORO AAP OAQ",  # sand and mud, lichen lithosere, alkaline pans; water (the water mesh covers it)
}
# The rest of TASVEG's scrub, heathland and coastal complexes (S group, 25 codes in the TASVEG 5 legend) are heath,
# as the mainland's heath and shrublands are (NVIS 30, 49, 21: `core.landcover`): coastal, wet, calcareous and
# subalpine heathland, the Leptospermum, Melaleuca, Kunzea, Banksia and Acacia scrubs, and the coastal complexes.
# Their tea-tree, wattle and banksia crowns stand on it as before (`core.species`). The research's Q12, built
# before the in-game look at the mainland heath. The H group's alpine heaths stay moorland.
TASVEG = {code: key for key, codes in _TASVEG.items() for code in codes.split()}
# The rest of each group: dry and wet eucalypt forest, rainforest and non-eucalypt forest are forest (no Grass FX
# there); then scrub and heathland, grassland, moorland, highland treeless, wetland, natural bare ground, and
# modified land.
_GROUPS = {"D": FOREST, "W": FOREST, "R": FOREST, "N": FOREST, "S": HEATH, "G": TUSSOCK, "M": MOOR, "H": MOOR,
           "A": WET, "O": BARE, "F": PASTURE}


def tasveg_class(code: str) -> str:
    """The ground class of a TASVEG VEGCODE: by the code, else by its group's letter, else UNKNOWN."""
    code = (code or "").strip().upper()
    if code in TASVEG:
        return TASVEG[code]
    return _GROUPS.get(code[:1], UNKNOWN) if len(code) == 3 else UNKNOWN


def tasveg_areas(communities: Iterable) -> list[tuple[shapely.Geometry, str]]:
    """(polygon, class) for TASVEG communities (anything with `.polygon` and `.code`, e.g. `species.Community`)."""
    return [(c.polygon, tasveg_class(c.code)) for c in communities]


def with_crops(areas: list[tuple[shapely.Geometry, str]], crops: list[tuple[shapely.Geometry, str]]) -> list:
    """`areas` with `crops` (polygon, class) laid over their pasture alone: a land use map's paddocks are drawn
    coarser than a vegetation map's, so the bush and wetland beside one stay as they are."""
    pasture = [g for g, k in areas if k == PASTURE and not g.is_empty]
    if not pasture or not crops:
        return areas
    fields = np.array([g for g, _ in crops], dtype=object)
    p, f = shapely.STRtree(fields).query(pasture, predicate="intersects")
    cut = shapely.intersection(np.array(pasture, dtype=object)[p], fields[f])
    return [(g, crops[i][1]) for g, i in zip(cut, f) if g.area > 0] + areas


def warped(xy: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """Each point moved by up to EDGE_DITHER_M (more far from the road) east-west and north-south, in smooth 11-41 m
    waves of where it is:
    where a class is looked up, so a mapped edge comes out ragged at the waves' scale, and neighbouring
    triangles move together rather than each its own way (the per-triangle dither this replaces made a 12 m band of
    wedges). The waves are three a direction, the second and third weaker, summing to at most 1."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    reach = EDGE_DITHER_M * np.clip(np.asarray(dist, dtype=float) / 60.0, 1.0, 5.0)
    x, y = xy[:, 0], xy[:, 1]
    wx = (np.sin(2 * np.pi * y / 23 + 1.3) + 0.7 * np.sin(2 * np.pi * (x + y) / 37 + 4.1)
          + 0.5 * np.sin(2 * np.pi * x / 13 + 0.2))
    wy = (np.sin(2 * np.pi * x / 29 + 2.7) + 0.7 * np.sin(2 * np.pi * (x - y) / 41 + 0.6)
          + 0.5 * np.sin(2 * np.pi * y / 11 + 3.3))
    return xy + np.column_stack([wx, wy]) / 2.2 * reach[:, None]


def _canopy_wave(xy: np.ndarray) -> np.ndarray:
    """A smooth field of position, -1 to 1, in waves of 70-150 m: how far the change to canopy is moved in or out
    (CANOPY_BLEND_M), so it's a wavy line round the road rather than a per-triangle scatter."""
    x, y = xy[:, 0], xy[:, 1]
    return (np.sin(2 * np.pi * x / 97 + 0.4) + 0.8 * np.sin(2 * np.pi * (x - y) / 151 + 2.2)
            + 0.6 * np.sin(2 * np.pi * y / 71 + 4.4)) / 2.4


class GroundMap:
    """Ground classes over a corridor, from areas each of one class: the class at any point."""

    def __init__(self, areas: list[tuple[shapely.Geometry, str]], attributions: tuple = ()):
        self.areas = [(g, k) for g, k in areas if not g.is_empty]
        self.attributions = attributions  # the sources to credit (`providers.base.Attribution`s)
        self.look = TASMANIA  # the track's pieces and configurations (`LOOKS`)
        # Where the map has water (`WATER_CODES`), and the ground the track's water covers (`core.water`), once known.
        # The two never agree to the metre, so along the shore, in the shallows too, the ground takes the class of the
        # land beside it: no shards of bare rock between the water and the grass.
        self.water_areas: list[shapely.Geometry] = []
        self.water = None
        self._made_of, self._made = (), ()  # `_waters`, and the water they were made from
        self.notes: tuple[str, ...] = ()  # sources that were missing, for grass.json
        self.cuts = True  # whether the cut batters are marked (only on a fine DEM: `mesh_stage.cut_batters`)
        # The grass in each month, January first (GREEN, FADING or STRAW), where it follows the game's date
        # (`core.grass_year`).
        self.months: tuple[int, ...] | None = None
        self.paved: Callable[[np.ndarray], np.ndarray] | None = None  # whether points are paved (`paved.Roofs.paved`)
        self.yards = None  # petrol stations', car parks' and streets' ground, whose edge is a sharp line (`paved.Roofs`)
        # How high what grows round points stands (metres, NaN where nobody measured it), for a map that knows.
        self.growth: Callable[[np.ndarray], np.ndarray] | None = None
        # How bushes stand on a class, where it isn't heath as the mainland's: (share of the ground, metres high, one of
        # `core.shrubs`' models).
        self.bushes: dict[str, tuple[float, float, int]] | None = None

    def __len__(self) -> int:
        return len(self.areas)

    def classes(self, xy: np.ndarray) -> np.ndarray:
        """The class key at each point: the first area holding it, else UNKNOWN."""
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        out = np.full(len(xy), UNKNOWN, dtype=object)
        if not len(xy) or not self.areas:
            return out
        # Each area against an index of the points, as `species.VegetationMap.at` does: shapely prepares the
        # query geometry, so a few hundred detailed polygons against many points is fast.
        polys, pts = in_parts.query(shapely.STRtree(shapely.points(xy)), [g for g, _ in self.areas], "intersects", rows=1)
        order = np.lexsort((polys, pts))
        pts, polys = pts[order], polys[order]
        first = np.unique(pts, return_index=True)[1]
        keys = np.array([k for _, k in self.areas], dtype=object)
        out[pts[first]] = keys[polys[first]]
        return out

    def _waters(self) -> tuple[shapely.Geometry, ...]:
        """The map's water, its shore and what's near it, and the track's water with its strip of shore and without its
        shallows. Made once: the ground is asked about in turns, more than ten for a long road (`class_edges.refine`)."""
        given = (self.water, *self.water_areas)
        if len(given) != len(self._made_of) or any(a is not b for a, b in zip(given, self._made_of)):
            wet = shapely.union_all(self.water_areas)
            made = (wet, wet.boundary, wet.buffer(5 * EDGE_DITHER_M), self.water.buffer(WATER_STRIP_M),
                    self.water.buffer(-WATER_SHALLOWS_M))
            for g in made:
                shapely.prepare(g)
            self._made_of, self._made = given, made
        return self._made

    def _beside_water(self, xy: np.ndarray, keys: np.ndarray) -> np.ndarray:
        if self.water is None or not self.water_areas:
            return keys
        bare = np.flatnonzero(keys == BARE)
        if not len(bare):
            return keys
        wet, shore, near, dry, deep = self._waters()
        x, y = xy[bare].T
        strip = bare[shapely.contains_xy(near, x, y) & shapely.contains_xy(dry, x, y)
                     & ~shapely.contains_xy(deep, x, y)]
        if len(strip):
            ends = shapely.get_coordinates(shapely.shortest_line(shapely.points(xy[strip]), shore))
            ends = ends.reshape(-1, 2, 2)
            way = ends[:, 1] - ends[:, 0]
            inside = shapely.contains_xy(wet, *xy[strip].T)
            way *= np.where(inside, 1.0, -1.0)[:, None] / np.maximum(np.hypot(*way.T), 1e-6)[:, None]
            land = self.classes(ends[:, 1] + way * 2.0)
            use = (land != BARE) & (land != UNKNOWN)
            keys[strip[use]] = land[use]
        return keys

    def materials(self, xy: np.ndarray, dist: np.ndarray, laid: bool = True) -> np.ndarray:
        """The terrain material at each point, `dist` metres from the centreline: the class of a point near it
        (`warped`), with forest far from the road drawn as canopy (beyond CANOPY_FROM_M, moved in or out by up to
        half CANOPY_BLEND_M in long waves), and scrub whose height is measured (`growth`) as bush from BUSH_FROM_M. A city
        centre, a petrol station, a car park and a street are paved, or gravel, a sports ground mown or painted, and a
        beach sand, whatever the map says. Over the terrain's triangles `classmap.tidy` then clears what speckle is left
        and merges small regions. `laid` False: without what people laid."""
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        keys = self._beside_water(xy, self.classes(warped(xy, dist)))
        far = np.asarray(dist, dtype=float) + CANOPY_BLEND_M / 2 * _canopy_wave(xy) > CANOPY_FROM_M
        keys[(keys == FOREST) & far] = CANOPY
        if self.growth is not None:
            out = np.asarray(dist, dtype=float) + BUSH_BLEND_M / 2 * _canopy_wave(xy) > BUSH_FROM_M
            scrub = keys == HEATH
            keys[scrub] = np.where(out[scrub], BUSH, ROUGH)  # the bushes drawn one by one stand on rank grass
        if self.yards is not None:  # sand is land, too: a bank on a beach is sand
            bare = np.flatnonzero(keys == BARE)
            keys[bare[self.yards.by_sand(xy[bare])]] = SAND
            keys[self.yards.on_sand(xy)] = SAND
        if laid and self.yards is not None:
            keys[self.yards.on_oval(xy)] = OVAL
            keys[self.yards.on_bare(xy)] = GRAVEL
        if laid and self.paved is not None:
            keys[self.paved(xy)] = PAVED
        if laid and self.yards is not None:
            keys[self.yards.on_street(xy)] = STREET
            keys[self.yards.on_court(xy)] = COURT
        found, code = np.unique(keys.astype(str), return_inverse=True)
        return np.array([BY_KEY[k].material for k in found], dtype=object)[code]


# -- Grass FX (extension/ext_config.ini) -------------------------------------------------------------------------
# Keys and their sources (CSP: cup.acstuff.club/docs/csp/tracks/grass-fx; CFG: acc-extension-config at 433c553):
# - TEXTURE, TEXTURE_GRID: "TEXTURE = grass_fx/highlands.dds ; located next to config file", "TEXTURE_GRID = 8, 3
#   ; columns and rows" (CSP, "Custom textures"). A track's own atlas: CFG config/tracks/highforce.ini
#   (TEXTURE = GrassFX_COL.dds, TEXTURE_GRID = 8, 4).
# - MASK_BLUR: "Adjustments will be blurred according to this parameter ... values from 0 to 3" (CSP); 2 as in CFG
#   config/tracks/sakina_hill.ini. It softens the change of grass at a class's edge.
# - SHAPE_SIZE, SHAPE_TIDY, SHAPE_CUT, and TRIM_PERIOD with two values per SHAPE_ key, "a value at the beginning
#   of trim period" and "for the end", the period "duration in days" (CSP, "Shape settings and trimming").
#   "Higher size value lowers density. Default value, 1.0, corresponds to pretty low track grass."
# - MASK_MAIN_THRESHOLD, MASK_RED_THRESHOLD, MASK_MIN_LUMINANCE, MASK_MAX_LUMINANCE (CSP, "Spawn mask settings";
#   defaults 0.5, 0.05, 0.02, 0.35, and "-1, 0, -1, 1" spawns everywhere).
# - [GRASS_FX_CONFIGURATION_A] to _D: "the same parameters as [GRASS_FX]: shape and color mask", and
#   TEXTURE_BASE_CHANCE and TEXTURE_GROUP_n_CHANCE (CSP, "Local adjustments" and "Custom textures").
# - [GRASS_FX_TEXTURE_GROUP_n] with PIECE_n = column, row[, width, height] ("columns index start at 1, but rows
#   index start at 0"), PIECE_n_CHANCE and PIECE_n_WIND ("default value is 1") (CSP, "Custom textures").
# - [GRASS_FX_ADJUSTMENT_n] with MATERIALS and MAP = configuration, intensity ("with 0 intensity, basic [GRASS_FX]
#   configuration will be used. anything in-between will blend values") (CSP, "Local adjustments"). Numbered
#   sections as in CFG config/tracks/sakina_hill.ini ([GRASS_FX_ADJUSTMENT_1]).
# Left out on purpose: TEXTURE_BASE_CHANCE = 0 and COLOR_SAMPLE_MIP_LEVEL (they work only from CSP 0.3.0, and
# 0.2.11 is the baseline); [EXTRA_FX] FORCE_GRASSFX_GBUFFER_PASS (only if tall grass looks see-through against
# water in game); and keys only seen in shipped configs (HEIGHT_MULT, COLOR_FACTOR, EDGE_MULT, [GRASS_FX_AREA_n]).

# The atlas's pieces in four groups (`grassfx` draws them). Each: (piece, chance, wind); None leaves CSP's default.
GROUPS = (
    # 0: tussock: Poa fountains, a Themeda tuft with rust seed heads, rank grass gone to seed.
    ((grassfx.POA, None, None), (grassfx.POA_2, None, None), (grassfx.THEMEDA, 0.3, None), (grassfx.RANK, 0.5, None)),
    # 1: buttongrass: two hummocks, and one in flower on stalks that sway less.
    ((grassfx.BUTTONGRASS, None, None), (grassfx.BUTTONGRASS_2, None, None),
     (grassfx.BUTTONGRASS_FLOWERING, 0.15, 0.3)),
    # 2: rushes and sedges.
    ((grassfx.RUSHES, None, 0.5), (grassfx.SEDGE, None, None)),
    # 3: bracken, green and part browned.
    ((grassfx.BRACKEN, None, 0.6), (grassfx.BRACKEN_BROWN, 0.5, 0.6)),
)

# Every configuration names all four groups' chances, those it doesn't use as 0: what CSP does with a chance left
# out isn't documented.
NO_PIECES = {f"TEXTURE_GROUP_{g}_CHANCE": "0" for g in range(4)}
# The base [GRASS_FX] is pasture and towns: CSP's default shape (no SHAPE_ keys) and its base blades only, as on a
# track without the pack, where they look the same and cost no more (in game, 9 Nov 2026: SHAPE_SIZE 2 and a 5%
# chance of tussock pieces here, with a greener ground, made Grasstree Hill 5.4% slower).
BASE = {"TEXTURE_BASE_CHANCE": "1", **NO_PIECES}
CONFIGURATIONS = {
    # A: the mown verge and short herbland: cut every six weeks, short and tidy just after. Never under CSP's default
    # size, since "Higher size value lowers density": it's the grass nearest the car, where Grass FX draws most.
    "A": {"TRIM_PERIOD": "42", "SHAPE_SIZE": "1, 1.3", "SHAPE_CUT": "1, 0.4", "SHAPE_TIDY": "1, 0.5",
          "TEXTURE_BASE_CHANCE": "1", **NO_PIECES},
    # B: native tussock grassland: tall clumps on straw to blue-green ground, so a mask that takes in straw but
    # not bare soil.
    "B": {"SHAPE_SIZE": "3.5", "SHAPE_TIDY": "0", "MASK_MAIN_THRESHOLD": "0.2", "MASK_RED_THRESHOLD": "0.3",
          "MASK_MAX_LUMINANCE": "0.5", "TEXTURE_BASE_CHANCE": "1", **NO_PIECES, "TEXTURE_GROUP_0_CHANCE": "1"},
    # C: buttongrass moorland, sedgeland and wetland: olive and tan grow too; dark peat stays bare, by luminance.
    "C": {"SHAPE_SIZE": "3", "SHAPE_TIDY": "0", "MASK_MAIN_THRESHOLD": "-1", "MASK_RED_THRESHOLD": "0",
          "MASK_MIN_LUMINANCE": "0.05", "MASK_MAX_LUMINANCE": "1", "TEXTURE_BASE_CHANCE": "0.5",
          **NO_PIECES, "TEXTURE_GROUP_1_CHANCE": "1", "TEXTURE_GROUP_2_CHANCE": "0.3"},
    # D: bracken and rough regrowth: fronds and rank grass.
    "D": {"SHAPE_SIZE": "2.5", "SHAPE_TIDY": "0", "TEXTURE_BASE_CHANCE": "1",
          **NO_PIECES, "TEXTURE_GROUP_0_CHANCE": "0.3", "TEXTURE_GROUP_3_CHANCE": "1"},
}
MASK_BLUR = "2"


# -- looks: which pieces and configurations a track has ----------------------------------------------------------
# CSP allows four configurations and four texture groups in one atlas a track, so each look is its own set of them,
# its own atlas of today's 8 x 4 grid (`grassfx.LAYOUTS`), chosen per track: Tasmania's (TASVEG), or on the mainland
# the arid test (`landcover.arid_share`). Every number is a starting guess, to tune in game with the Grass FX debug
# app (`docs/known-issues.md`).

@dataclass(frozen=True)
class Look:
    key: str
    groups: tuple  # four texture groups (an empty one is left out of ext_config.ini)
    configurations: dict
    # Classes whose configuration differs from their `GroundClass` in this look: key -> (configuration, weight).
    configs: dict
    # Classes whose ground texture differs in this look: key -> `textures.LIBRARY` name.
    textures: dict
    verge: str = "grass"  # the mown verge's texture
    roads: str = ""  # which of `textures.DRY_LOOKS` the loose roads take, by the end of its name
    plants: str = ""  # whose atlas it draws (`grassfx.LAYOUTS`), where that isn't its own
    base: dict = field(default_factory=dict)  # what its base [GRASS_FX] has beside BASE
    summer: int = 0  # of the looks that are green or made from one: how dry its grass is (GREEN to DRY, below)

    def config(self, c: GroundClass) -> tuple[str | None, float]:
        return self.configs.get(c.key, (c.config, c.weight))

    def texture(self, c: GroundClass) -> str:
        return self.textures.get(c.key, c.texture)

    def road(self, texture: str) -> str:
        """A road's texture in this look, from its usual one (`gravel_road_narrow`, `dirt_road_fade`)."""
        if not self.roads or not texture.startswith(("gravel_road", "dirt_road")):
            return texture
        stem = re.sub("(_fade|_damp|_damp_ends)$", "", texture)
        return stem + self.roads + texture[len(stem):]

    def usual_road(self, texture: str) -> str:
        """The other way round: a road's usual texture, from its one in this look."""
        return texture.replace(self.roads, "", 1) if texture.startswith(("gravel_road", "dirt_road")) else texture


TASMANIA = Look("tasmania", GROUPS, CONFIGURATIONS, {}, {})


def _saltbush(group: int) -> dict[str, str]:
    """D in the mainland's looks: saltbush and bluebush, rounded shrubs, not ragged grass, from texture `group`. The
    silver-grey patches of `ground_chenopod` pass the mask and its red-brown loam doesn't."""
    return {"SHAPE_SIZE": "2", "SHAPE_TIDY": "0.5", "MASK_MAIN_THRESHOLD": "0.1", "MASK_RED_THRESHOLD": "0.15",
            "MASK_MAX_LUMINANCE": "0.6", "TEXTURE_BASE_CHANCE": "0.2", **NO_PIECES,
            f"TEXTURE_GROUP_{group}_CHANCE": "1"}


def _saltbush_group(first: grassfx.Piece) -> tuple:
    """The mainland's saltbush texture group: two mounds of small dense leaves (`first` and `SALTBUSH_2`), and a
    bluebush dome."""
    return ((first, None, 0.2), (grassfx.SALTBUSH_2, None, 0.2), (grassfx.BLUEBUSH, 0.4, 0.2))


# Temperate mainland: heath shrubs in group 1 in place of buttongrass, and C is heath (wetland on its own darker
# ground shares it, as it shares moorland's in Tasmania). Group 3 and D are saltbush, as the arid look's group 2
# and D, for the chenopod ground of the Riverina and the Murray and the EVCs' samphire and chenopod shrublands,
# which took bracken before. CSP allows only four configurations, so regrowth, which had D with bracken, takes
# sparse tussock (B at 0.6) with the rank grass it had from group 0; bracken fernland (TASVEG's FPF) is Tasmania's
# only.
TEMPERATE_GROUPS = (
    GROUPS[0],
    # 1: heath: two low rounded shrubs, and one in flower (pink, white or yellow) that sways less.
    ((grassfx.HEATH, None, 0.6), (grassfx.HEATH_2, None, 0.6), (grassfx.HEATH_FLOWERING, 0.25, 0.4)),
    GROUPS[2],
    # 3: saltbush (`_saltbush_group`), the first mound in cells of its own (the sedge holds the arid one's).
    _saltbush_group(grassfx.SALTBUSH_TEMPERATE),
)
TEMPERATE = Look("temperate", TEMPERATE_GROUPS, {
    **CONFIGURATIONS,
    # C: heath, with a few sedges; the grey-green passes the mask and the pale sand doesn't.
    "C": {"SHAPE_SIZE": "2.5", "SHAPE_TIDY": "0.2", "MASK_MAIN_THRESHOLD": "0.2", "MASK_RED_THRESHOLD": "0.2",
          "TEXTURE_BASE_CHANCE": "0.5", **NO_PIECES, "TEXTURE_GROUP_1_CHANCE": "1", "TEXTURE_GROUP_2_CHANCE": "0.2"},
    # D: saltbush and bluebush, as the arid look's.
    "D": _saltbush(3),
}, {ROUGH: ("B", 0.6)}, {})

# Arid: spinifex in group 1 and C, saltbush and bluebush in group 2 and D; tussock stands in for Mitchell grass.
# Group 3 is unused. Wetland and regrowth (rare out there) take the base configuration, as pasture does. A cut
# batter is red rock and earth.
ARID_GROUPS = (
    GROUPS[0],
    # 1: spinifex: two hummocks of stiff radiating needles, and one with straw seed stalks.
    ((grassfx.SPINIFEX, None, 0.3), (grassfx.SPINIFEX_2, None, 0.3), (grassfx.SPINIFEX_SEEDING, 0.3, 0.6)),
    # 2: saltbush (`_saltbush_group`).
    _saltbush_group(grassfx.SALTBUSH),
    (),
)
ARID = Look("arid", ARID_GROUPS, {
    "A": CONFIGURATIONS["A"],
    "B": CONFIGURATIONS["B"],
    # C: spinifex. Synced blades take the ground's colour: the olive-straw hummock patches must pass the mask and the
    # red-orange sand fail it (the mask's formula isn't documented: tune).
    "C": {"SHAPE_SIZE": "2.5", "SHAPE_TIDY": "0", "MASK_MAIN_THRESHOLD": "0.15", "MASK_RED_THRESHOLD": "0.25",
          "MASK_MAX_LUMINANCE": "0.6", "TEXTURE_BASE_CHANCE": "0.3", **NO_PIECES, "TEXTURE_GROUP_1_CHANCE": "1"},
    # D: saltbush and bluebush (`_saltbush`).
    "D": _saltbush(2),
}, {WET: ("", 1.0), ROUGH: ("", 1.0)}, {CUT: "ground_cut_red"}, verge="verge_arid", roads="_red")

# Tasmania's heath: a Tasmanian track with more heath than moorland within 250 m of its road (`tasmania_look`), the
# east and north coasts' heathland and scrub, takes the temperate look's heath shrubs in group 1 in place of
# buttongrass, and its C, with every other group and configuration Tasmania's (bracken stays). Moorland on its own
# ground then grows the shrubs, as buttongrass moorland's emergent shrubs do (TASVEG's MBS). A track with more
# moorland keeps Tasmania's look, its heath growing buttongrass on heath's ground, as wet heath does.
TASMANIA_HEATH = Look("tasmania_heath", (GROUPS[0], TEMPERATE_GROUPS[1], GROUPS[2], GROUPS[3]), {
    **CONFIGURATIONS, "C": TEMPERATE.configurations["C"]}, {}, {})

# Tropical savanna, always in the dry season (`core.savanna`): tall annual grass in group 0 and B, spinifex in group 1
# and C (the sandstone country's), rushes and sedges in D for wetland. The grass is cured, so the ground is straw and
# every mask that grows grass takes straw in: brighter than Tasmania's tussock, hence the higher MASK_MAX_LUMINANCE. The
# red-brown earth between fails it. Saltbush, rare up there, takes the base configuration.
_STRAW = {"MASK_MAIN_THRESHOLD": "0.15", "MASK_RED_THRESHOLD": "0.25", "MASK_MAX_LUMINANCE": "0.75"}
SAVANNA_LOOK = Look("savanna", (
    # No kangaroo grass: in game its dark seed heads hung in the straw as loose dots.
    ((grassfx.SPEARGRASS, None, None), (grassfx.SPEARGRASS_2, None, None), (grassfx.POA, 0.3, None),
     (grassfx.RANK, 0.3, None)),
    ARID_GROUPS[1],
    GROUPS[2],
    (),
), {
    "A": {**CONFIGURATIONS["A"], **_STRAW},
    # B: grass about a metre tall (4.5 stood 1.1-1.4 m in game), thinner than Tasmania's tussock ("Higher size value
    # lowers density").
    "B": {"SHAPE_SIZE": "4.0", "SHAPE_TIDY": "0", **_STRAW, "TEXTURE_BASE_CHANCE": "0.6", **NO_PIECES,
          "TEXTURE_GROUP_0_CHANCE": "1"},
    "C": ARID.configurations["C"],
    "D": {**CONFIGURATIONS["C"], "TEXTURE_GROUP_1_CHANCE": "0", "TEXTURE_GROUP_2_CHANCE": "1"},
}, {WET: ("D", 1.0), ROUGH: ("B", 0.6), HEATH: ("C", 0.5), CHENOPOD: ("", 1.0), CHENOPOD_W: ("", 1.0)},
    {CUT: "ground_cut_red"}, verge="verge_savanna", roads="_red")

# Europe, north of the Mediterranean (`regions.mapped`): green fields all year, olive hill grass, brown heather, grey stone
# in the cuttings. Its plants are the temperate look's: heath's low shrubs, half as high, are its heather.
EUROPE = replace(TEMPERATE, key="europe", plants="temperate",
                 configurations={**TEMPERATE.configurations, "C": {**TEMPERATE.configurations["C"], "SHAPE_SIZE": "1.5"}},
                 textures={PASTURE: "ground_meadow", TUSSOCK: "ground_hill_grass", HEATH: "ground_heather",
                           CUT: "ground_cut_grey"})
# The Alps: as Europe, but the open land above the trees is a meadow as short as a grazed one, green with grey stones in it,
# and bare ground is grey rock and scree.
ALPS = replace(EUROPE, key="alps", configs={**EUROPE.configs, TUSSOCK: ("A", 0.8)},
               textures={**EUROPE.textures, TUSSOCK: "ground_alp", BARE: "ground_scree"})

# How dry the grass is in midsummer (`providers.silo.dry_country`, whose values these are), for the looks that are green:
# Tasmania's two and the temperate mainland's (`cured`). The bush, heath, wetland and native tussock keep their own ground.
# - Fading: verges and paddocks part green, part straw.
# - Straw: the verge is cured, as the savanna's is, and so are paddocks, which are dry pasture (`landcover.classify`, and
#   `dried` in Tasmania) rather than pasture. Pasture is then towns alone, whose watered lawns and gardens keep it
#   part green, on the strips behind the kerbs too (`kerbs.GRASS_MATERIAL`).
# - Dry all year, where the climate is dry but the region's bush doesn't make it arid (`landcover`): the wheat belts, the
#   Darling Downs' west and the Mitchell grass plains. As straw, but the paddocks show the arid look's red-brown soil, and
#   grow few blades. Mainland only.
# The blades take the ground's colour, so each mask takes that ground in: native tussock's for the fading ground, whose
# greens and straw are like its own, and the savanna's for straw. Both were set in game on their own ground.
GREEN, FADING, STRAW, DRY = range(4)
_CURED = ("", "_fading", "_straw", "_dry")  # ends a look's name
_FADED = {k: CONFIGURATIONS["B"][k] for k in ("MASK_MAIN_THRESHOLD", "MASK_RED_THRESHOLD", "MASK_MAX_LUMINANCE")}


# On a European road mostly over open moor (`on_moor`) the verge is part tawny: a green one was a bright strip with a hard
# edge against the brown (Dartmoor, in the game).
EUROPE_MOOR = replace(EUROPE, key="europe_moor", verge="verge_moor", configurations={
    **EUROPE.configurations, "A": {**EUROPE.configurations["A"], **_FADED}})


def _faded_look(look: Look) -> Look:
    return replace(look, key=look.key + "_fading", plants=look.key, verge="verge_fading", roads="_fading", base=_FADED,
                   summer=FADING,
                   textures={**look.textures, PASTURE: "ground_fading"},
                   configurations={**look.configurations, "A": {**look.configurations["A"], **_FADED}})


def _straw_look(look: Look) -> Look:
    configurations = {**look.configurations, "A": {**look.configurations["A"], **_STRAW}}
    if look.config(BY_KEY[ROUGH])[0] == "D":  # Tasmania's, beside the bracken
        configurations["D"] = {**configurations["D"], **_STRAW}
    return replace(look, key=look.key + "_straw", plants=look.key, verge="verge_savanna", roads="_dry", base=_STRAW,
                   summer=STRAW,
                   textures={**look.textures, PASTURE: "ground_fading", PASTURE_DRY: "ground_straw",
                             ROUGH: "ground_rough_dry"}, configurations=configurations)


TEMPERATE_DRY = replace(TEMPERATE, key="temperate_dry", plants="temperate", verge="verge_savanna", roads="_dry",
                        summer=DRY, textures={PASTURE: "ground_fading"})
# Round the Mediterranean (`regions.cyprus`): as straw as the temperate mainland's summer, and pale stone in the cuttings.
MEDITERRANEAN = replace(_straw_look(TEMPERATE), key="mediterranean", plants="temperate")
MEDITERRANEAN = replace(MEDITERRANEAN, textures={**MEDITERRANEAN.textures, CUT: "ground_cut_grey"})
# America west of the prairies (`regions.usa`). The Rockies: as the Alps, but the valleys' grass is part straw by midsummer and
# sagebrush is grey-green. The red rock country round the Colorado Plateau: straw over red earth, in the cuttings too.
ROCKIES = replace(_faded_look(ALPS), key="rockies", plants="temperate")
ROCKIES = replace(ROCKIES, textures={**ROCKIES.textures, HEATH: "ground_heath"})
RED_ROCK = replace(MEDITERRANEAN, key="red_rock", roads="_red", textures={
    **MEDITERRANEAN.textures, CUT: "ground_cut_sandstone", BARE: "ground_bare_sandstone"})
ALL_YEAR = (EUROPE, EUROPE_MOOR, ALPS, MEDITERRANEAN, ROCKIES, RED_ROCK)  # whose grass is as built whatever the month
GREEN_LOOKS = (TASMANIA, TASMANIA_HEATH, TEMPERATE)
_STRAW_LOOKS = (*map(_straw_look, GREEN_LOOKS), TEMPERATE_DRY)
# A straw look on a road mostly in town: its verge is as green as the lawns behind it (`in_town`).
_TOWN_LOOKS = tuple(replace(look, key=look.key + "_town", verge="verge_fading", roads="_fading") for look in _STRAW_LOOKS)
LOOKS = {look.key: look for look in (*GREEN_LOOKS, *map(_faded_look, GREEN_LOOKS), *_STRAW_LOOKS, *_TOWN_LOOKS, ARID,
                                     SAVANNA_LOOK, *ALL_YEAR)}
TOWN_SHARE = 0.4  # of the ground beside the road, for it to be mostly in town; the rest is often trees over houses


def cured(look: Look, state: int) -> Look:
    """One of GREEN_LOOKS with its grass GREEN (itself), FADING, STRAW or, on the mainland, DRY."""
    return LOOKS[look.key + _CURED[state if look is TEMPERATE else min(state, STRAW)]]


def in_month(look: Look, state: int) -> Look | None:
    """The look whose textures a track built in `look` takes while its grass is GREEN, FADING or STRAW; None for a look
    whose grass is the same all year (the arid one and the savanna's)."""
    green = LOOKS[look.plants or look.key]
    if green not in GREEN_LOOKS or look in ALL_YEAR:
        return None
    found = cured(green, DRY if state == STRAW and look.summer == DRY else state)
    return LOOKS[found.key + "_town"] if look in _TOWN_LOOKS and state >= STRAW else found


def in_town(look: Look, beside: Iterable[str]) -> Look:
    """`look`, or a straw look's town form where the road is mostly in town: the ground `beside` it (class keys at points
    along both sides) is town for TOWN_SHARE and more of it than paddocks. In a straw look, pasture is town."""
    beside = list(beside)
    town = beside.count(PASTURE)
    if look not in _STRAW_LOOKS or town < max(TOWN_SHARE * len(beside), beside.count(PASTURE_DRY), 1):
        return look
    return LOOKS[look.key + "_town"]


def on_moor(look: Look, beside: Iterable[str]) -> Look:
    """`look`, or Europe's for a road mostly over moor: `beside` it (as `in_town`'s) more is heather or hill grass than not."""
    beside = list(beside)
    moor = sum(k in (HEATH, TUSSOCK, MOOR) for k in beside)
    return EUROPE_MOOR if look == EUROPE and 2 * moor > len(beside) else look


def dried(areas: list[tuple[shapely.Geometry, str]], towns: Iterable[shapely.Geometry]) -> list:
    """`areas` with their pasture as dry pasture, but for the `towns` among them."""
    kept = {id(g) for g in towns}
    return [(g, PASTURE_DRY if k == PASTURE and id(g) not in kept else k) for g, k in areas]


def tasmania_look(shares: dict[str, float], look: Look = TASMANIA) -> Look:
    """A Tasmanian track's look from its ground's shares by material within 250 m of the road
    (`mesh_stage._ground_shares`): Tasmania's heath where heath outweighs moorland, else Tasmania's; its grass as dry as
    in `look`, the map's."""
    heath, moor = shares.get(BY_KEY[HEATH].material, 0.0), shares.get(BY_KEY[MOOR].material, 0.0)
    return LOOKS[(TASMANIA_HEATH if heath > moor else TASMANIA).key + look.key.removeprefix(TASMANIA.key)]


def grows(material: str, look: Look = TASMANIA) -> bool:
    """Whether Grass FX grows on a ground material (a class with a configuration, or the verge)."""
    c = BY_MATERIAL.get(material)
    return material in VERGE_MATERIALS if c is None else look.config(c)[0] is not None


def grass_fx(materials: Iterable[str], look: Look = TASMANIA) -> tuple[dict[str, str], list[tuple[str, dict[str, str]]]]:
    """The grass pack's part of ext_config.ini, for a track whose KN5 has `materials`: the keys [GRASS_FX] gains
    beside its material lists, and the sections after it (texture groups, configurations A to D, and an
    adjustment per configuration and weight, naming the materials present that take it), in the track's `look`."""
    present = set(materials)
    keys = {"MASK_BLUR": MASK_BLUR, "TEXTURE": grassfx.FILE,
            "TEXTURE_GRID": f"{grassfx.COLUMNS}, {grassfx.ROWS}", **BASE, **look.base}
    sections: list[tuple[str, dict[str, str]]] = []
    for g, pieces in enumerate(look.groups):
        if not pieces:
            continue
        values: dict[str, str] = {}
        for n, (piece, chance, wind) in enumerate(pieces):
            values[f"PIECE_{n}"] = piece.key()
            if chance is not None:
                values[f"PIECE_{n}_CHANCE"] = f"{chance:g}"
            if wind is not None:
                values[f"PIECE_{n}_WIND"] = f"{wind:g}"
        sections.append((f"GRASS_FX_TEXTURE_GROUP_{g}", values))
    sections += [(f"GRASS_FX_CONFIGURATION_{name}", dict(values)) for name, values in look.configurations.items()]
    maps: dict[tuple[str, float], list[str]] = {("A", 1.0): [m for m in VERGE_MATERIALS if m in present]}
    for c in CLASSES:
        config, weight = look.config(c)
        if config and c.material in present:
            maps.setdefault((config, weight), []).append(c.material)
    adjustments = [(cfg, w, mats) for (cfg, w), mats in sorted(maps.items()) if mats]
    for i, (cfg, w, mats) in enumerate(adjustments):
        sections.append((f"GRASS_FX_ADJUSTMENT_{i}", {"MATERIALS": ", ".join(mats),
                                                       "MAP": cfg if w == 1.0 else f"{cfg}, {w:g}"}))
    return keys, sections
