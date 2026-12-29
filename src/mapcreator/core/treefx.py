"""3D trees for Custom Shaders Patch Tree FX: procedural models, the `.bin` model format and the tree list.

Tree FX (CSP 0.1.79 and later) draws instanced 3D trees with LODs and distant billboards, listed in a text
file under the track's `extension/` folder. These are a track's only trees: the KN5 has none, so vanilla AC
(without CSP) shows none.

The models are generated here (dry and wet-forest eucalypts, wattle, tea-tree, myrtle, and pines grown and young), so
there's no licensing question. They share one bark atlas and one leaf atlas (`sprites`), so every model's
textures are the same bytes; the tree fern (`fern_model`), the bushes (`shrub_model`) and the street trees' own models
(`core.street_models`: palms, planes, jacarandas and the like) each add a texture that only they carry. CSP ships no
tree models of its own. Which model draws a tree comes from its height, and where there's a vegetation map from
its family too (`FAMILY_BANDS`, `core.species`). A model only a handful of a track's trees would draw costs as much as
any other, so it folds into a similar one (`fold_rare`).

Model format, re-implemented from the description of Content Manager's tree converter (the reference
writer, MS-PL); no code copied:
- A `.bin` is a zip holding `tree.ini`, one `.mesh` per LOD and the textures (DDS) under their base names.
- `.mesh`, little-endian:
  - int32 version 1, uint8 0, int32 texture count;
  - per texture: uint32 xxHash32 of the file (seed 0, never 0), int32 length, UTF-8 base name;
  - per material sub-mesh until the end: int32 diffuse index, int32 normal-map index, int32 index count
    and uint16 indices, int32 vertex count and 44-byte vertices;
  - an optional trailer (int32 -1, int32 4, float32): the trunk's half-width at its base, normalised.
- Vertex:
  - float32 position, normalised to the model's box: x / half-width, y / height, z / half-width;
  - float32 normal, float32 uv (v = 0 at the top of the image);
  - tangent as 3 unsigned bytes (t * 127.5 + 127.5) and a 0 byte;
  - two float16 (a second uv, 0);
  - bytes 255, 255, 255, 0 (AO, AO, wetness, extra).
- Triangles are stored wound so that cross(b - a, c - a) points away from the vertex normal, as the
  converter writes them. CSP draws trees two-sided and flips the normal on back faces.
- The shader tells leaves from bark by colour: (green - red) * MULT + OFFSET, clamped. So leaf textures
  are greener than red, and bark isn't (see `sprites`).

List (`trees.txt`) line: `tree: <model>.bin; pos=x, y, z; angle = <deg>; size = <mult>; width = <mult>`.
- Only `configure:` and `tree:` lines, no comments (see `trees_txt`).
- Position is in AC coordinates, at the tree's base.
- `size` scales the model's own height (tree.ini HEIGHT); `width` scales it horizontally only.
"""

from __future__ import annotations

import io
import struct
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree

from mapcreator.core import leaf_outline, package, reach, sprites, textures
from mapcreator.core.kn5 import tangents

UP = np.array([0.0, 1.0, 0.0])
# Every model's last LOD ends within this, so past it every tree draws as a billboard (`tree_ini`), as the 600 m
# reach was measured in game with. Ten heights put it at 84-267 m for most models, but at 273 m for the myrtle, 301 m
# for the pine and 457 m for the wet-forest eucalypt; their LODs shrink in step instead (the maintainer's decision, 6 Nov 2026).
LOD_REACH_M = 0.45 * reach.SCENERY_M
ZIP_DATE = (2020, 1, 1, 0, 0, 0)  # fixed, so the same model gives the same bytes
BARK_TILE_M = 2.4  # bark texture repeat along a branch; around it, a bark atlas column is used once
BARK_PAD = 2.0 / sprites.BARK_SIZE[0]  # keep clear of the neighbouring columns when the texture is filtered

VERTEX = np.dtype([("pos", "<f4", 3), ("normal", "<f4", 3), ("uv", "<f4", 2), ("tangent", "u1", 4),
                   ("uv2", "<f2", 2), ("extra", "u1", 4)])
assert VERTEX.itemsize == 44

MATERIALS = {"bark": ("bark.dds", "bark_nm.dds"), "leaves": ("leaves.dds", "leaves_nm.dds"),
             "fronds": ("fronds.dds", "leaves_nm.dds"),  # tree ferns only
             "shrubs": ("shrubs.dds", "leaves_nm.dds"),  # heath and gorse only
             "bush": ("bush.dds", "leaves_nm.dds"),  # New Zealand's bushes only
             "street": ("street.dds", "leaves_nm.dds")}  # the street trees' own models only (`street_models`)

# Per LOD: polygon sides for trunk, limbs and twigs (0 = left out), share of the leaf cards kept,
# and how much bigger the kept cards get so the crown keeps its fullness.
LOD_SIDES = ((10, 6, 4), (7, 4, 3), (5, 3, 0))
LOD_CARDS = (1.0, 0.5, 0.22)
LOD_CARD_SCALE = (1.0, 1.3, 1.85)


def _street_atlas():
    from mapcreator.core import street_models  # it imports this module

    return street_models.atlas()


# Materials drawn on square cards, and the picture each wears: their cards are written cut to what's on them
# (`leaf_outline`), in every LOD but the last, whose cards are too small on the screen to be worth the triangles. Not the
# bushes': their picture fills its square, so a cut takes off an eighth for twice the triangles.
CARDS = {"leaves": sprites.leaf_sprays, "street": _street_atlas}
# The lighter trees, for VR and older PCs (`Job.lighter_trees`): fewer of them away from the road (`thinned`).
LIGHTER_KEEP_M = 25.0  # every tree this near the road's edge stays: further than a trunk is solid (`scenery.TRUNK_REACH_M`)
# How near a taller tree that stays one goes, as a share of its own height: at LIGHTER_KEEP_M, and from LIGHTER_SPACED_M.
# Nearer where the ground rises from the road, as there the trees behind show between those in front, against the sky.
LIGHTER_SPACING, LIGHTER_SPACING_RISING = (0.5, 0.9), (0.25, 0.4)
LIGHTER_SPACED_M = 120.0
LIGHTER_RISE = (0.05, 0.25)  # metres up for each metre from the road: as level ground to here, and rising in full from here


# -- xxHash32 ------------------------------------------------------------------------

_P1, _P2, _P3, _P4, _P5 = 2654435761, 2246822519, 3266489917, 668265263, 374761393
_M = 0xFFFFFFFF


def _rotl(x: int, r: int) -> int:
    return ((x << r) | (x >> (32 - r))) & _M


def xxh32(data: bytes, seed: int = 0) -> int:
    """xxHash32, as Tree FX uses to identify a model's textures."""
    n = len(data)
    i = 0
    if n >= 16:
        v = [(seed + _P1 + _P2) & _M, (seed + _P2) & _M, seed & _M, (seed - _P1) & _M]
        stripes = n // 16
        words = struct.unpack_from(f"<{stripes * 4}I", data)
        v1, v2, v3, v4 = v
        for k in range(0, stripes * 4, 4):
            v1 = (_rotl((v1 + words[k] * _P2) & _M, 13) * _P1) & _M
            v2 = (_rotl((v2 + words[k + 1] * _P2) & _M, 13) * _P1) & _M
            v3 = (_rotl((v3 + words[k + 2] * _P2) & _M, 13) * _P1) & _M
            v4 = (_rotl((v4 + words[k + 3] * _P2) & _M, 13) * _P1) & _M
        h = (_rotl(v1, 1) + _rotl(v2, 7) + _rotl(v3, 12) + _rotl(v4, 18)) & _M
        i = stripes * 16
    else:
        h = (seed + _P5) & _M
    h = (h + n) & _M
    while i + 4 <= n:
        h = (_rotl((h + struct.unpack_from("<I", data, i)[0] * _P3) & _M, 17) * _P4) & _M
        i += 4
    while i < n:
        h = (_rotl((h + data[i] * _P5) & _M, 11) * _P1) & _M
        i += 1
    h ^= h >> 15
    h = (h * _P2) & _M
    h ^= h >> 13
    h = (h * _P3) & _M
    h ^= h >> 16
    return h


# -- geometry ------------------------------------------------------------------------

@dataclass
class Geometry:
    """One material's triangles in model metres: Y up, the base of the trunk at the origin. Triangles are
    wound counter-clockwise seen from the side their normals face, as everywhere else in mapcreator."""
    pos: np.ndarray
    nrm: np.ndarray
    uv: np.ndarray
    tri: np.ndarray


@dataclass
class _Parts:
    pos: list = field(default_factory=list)
    nrm: list = field(default_factory=list)
    uv: list = field(default_factory=list)
    tri: list = field(default_factory=list)
    count: int = 0

    def add(self, pos, nrm, uv, tri) -> None:
        self.pos.append(pos)
        self.nrm.append(nrm)
        self.uv.append(uv)
        self.tri.append(np.asarray(tri) + self.count)
        self.count += len(pos)

    def geometry(self) -> Geometry:
        pos, nrm = np.vstack(self.pos), np.vstack(self.nrm)
        nrm = nrm / np.linalg.norm(nrm, axis=1, keepdims=True)
        tri = np.vstack(self.tri).astype(np.int64)
        p0, p1, p2 = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
        flip = (np.cross(p1 - p0, p2 - p0) * nrm[tri].mean(axis=1)).sum(axis=1) < 0
        tri[flip] = tri[flip][:, [0, 2, 1]]
        return Geometry(pos, nrm, np.vstack(self.uv), tri)


def _unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def tube(points: np.ndarray, radii: np.ndarray, sides: int, parts: _Parts, bark: int = sprites.SMOOTH_BARK) -> None:
    """A branch as rings of `sides` vertices along `points`. Its bark is column `bark` of the shared bark atlas:
    once around the branch, and tiled in metres along it."""
    t = np.gradient(points, axis=0)
    t = _unit(t)
    a = np.cross(t[0], UP if abs(t[0][1]) < 0.95 else np.array([1.0, 0.0, 0.0]))
    a = a / np.linalg.norm(a)
    frames = []
    for ti in t:  # parallel transport, so the rings don't twist
        a = a - ti * np.dot(a, ti)
        a = a / np.linalg.norm(a)
        frames.append((a, np.cross(ti, a)))
    theta = np.linspace(0, 2 * np.pi, sides + 1)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    u = (bark + BARK_PAD + theta / (2 * np.pi) * (1 - 2 * BARK_PAD)) / sprites.BARK_COLUMNS
    pos, nrm, uv = [], [], []
    for p, r, (fa, fb), si in zip(points, radii, frames, s):
        d = np.cos(theta)[:, None] * fa + np.sin(theta)[:, None] * fb
        pos.append(p + r * d)
        nrm.append(d)
        uv.append(np.column_stack([u, np.full(sides + 1, si / BARK_TILE_M)]))
    ring = sides + 1
    tri = []
    for i in range(len(points) - 1):
        for j in range(sides):
            v00, v01, v10, v11 = i * ring + j, i * ring + j + 1, (i + 1) * ring + j, (i + 1) * ring + j + 1
            tri += [[v00, v10, v11], [v00, v11, v01]]
    parts.add(np.vstack(pos), np.vstack(nrm), np.vstack(uv), np.array(tri))


@dataclass(frozen=True)
class Kind:
    height: float  # metres, roughly the model's own height
    trunk: float  # share of the height where the limbs start
    limbs: tuple[int, int]
    limb_angle: tuple[float, float]  # degrees from vertical
    limb_length: float  # share of the height
    radius: float  # trunk radius at the base, metres
    leaf_cells: tuple[int, ...]  # cells of `sprites.leaf_sprays`
    leaf_size: float  # leaf card size, metres
    cards: int  # leaf cards per cluster at LOD 0
    twigs: int  # side branches per limb
    bark: int = sprites.SMOOTH_BARK  # column of the shared bark atlas
    conifer: bool = False  # a straight leader with whorls of near-level branches (`conifer_skeleton`)


KINDS = {
    "euc_tall": Kind(26.0, 0.42, (5, 7), (18, 38), 0.42, 0.42, (0, 1, 2), 2.6, 5, 3),
    "euc_spread": Kind(18.0, 0.33, (4, 7), (32, 58), 0.46, 0.38, (0, 1, 2), 2.3, 5, 3),
    "euc_young": Kind(12.0, 0.25, (5, 8), (15, 32), 0.32, 0.18, (0, 1, 2), 1.8, 4, 2),
    "wattle": Kind(7.5, 0.15, (5, 8), (38, 66), 0.5, 0.14, (sprites.WATTLE_CELL,), 1.6, 6, 3),
    # New kinds go last: `library` seeds each by its place, so the earlier models keep their shapes.
    # Tall wet-forest eucalypt (E. obliqua, E. regnans): a long clean bole and a small crown high up. Grey bark,
    # not the stringybarks' rough brown: under Tree FX's dimmed shading those trunks read near-black, a
    # plantation's even dark poles (mapcreator#45, the gaming PC's look).
    "euc_wet": Kind(50.0, 0.62, (4, 7), (20, 42), 0.2, 0.75, (0, 1, 2), 3.0, 5, 3, sprites.GREY_BARK),
    # Tea-tree and paperbark: stems from low down, steep and many, with fine foliage.
    "tea_tree": Kind(7.0, 0.1, (6, 9), (10, 32), 0.6, 0.1, (sprites.TEA_TREE_CELL,), 1.2, 6, 2, sprites.GREY_BARK),
    # Rainforest myrtle (Nothofagus cunninghamii): a dense, dark, domed crown from low down. Limbs start at a
    # fifth of the height and spread wider, with 3 leaf cards of 2.8 m a cluster. The first version (limbs from
    # 30%, 5 cards of 2 m) read as open eucalypt woodland in game, in Tasmania and in NSW's rainforest alike.
    # Leaf-card area is what costs (overdraw): 5 cards of 3.2 m read as rainforest but were 2.56x the old area
    # and cost 6.4% of frame rate on Lady Wakehurst (9.1% in its myrtle gully); 3 of 2.8 m is 1.18x the area,
    # 1,688 triangles at LOD 0 (was 2,032), reads the same, and costs 1.8% (2.3%) (mapcreator#62).
    "myrtle": Kind(25.0, 0.2, (7, 9), (40, 70), 0.42, 0.45, sprites.MYRTLE_CELLS, 2.8, 3, 3, sprites.GREY_BARK),
    # Radiata pine: a straight leader and whorls of level branches, conical; plantation rows come from the data.
    "pine": Kind(30.0, 0.28, (7, 9), (78, 98), 0.3, 0.4, sprites.PINE_CELLS, 2.2, 4, 0, sprites.PINE_BARK, True),
    # A young pine, for the 3-12 m trees of a young plantation: drawn as the grown pine they sat at Tree FX's
    # 0.3 size floor, so 54% of Dalgarth's pines stood 9 m tall whatever their height.
    "pine_young": Kind(10.0, 0.15, (6, 8), (75, 95), 0.34, 0.14, sprites.PINE_CELLS, 1.6, 4, 0, sprites.PINE_BARK,
                       True),
}
# Texture variants: another model's geometry (and seed) with other bark. Rough-barked dry eucalypts (stringybark,
# peppermint) look like the smooth gums in outline, so they reuse them.
# The deciduous trees (planes, elms, oaks, willows) are the broadleaf crowns again under names of their own, because Tree
# FX takes a season's colour per model file: native myrtles and wattles must stay green (`seasons`).
VARIANTS = {"euc_tall_rough": ("euc_tall", sprites.ROUGH_BARK), "euc_spread_rough": ("euc_spread", sprites.ROUGH_BARK),
            "deciduous": ("myrtle", sprites.GREY_BARK), "deciduous_small": ("wattle", sprites.GREY_BARK)}
# Fruit trees, planted in rows by `core.farm_rows`: small, and pruned to a narrow crown from low down. Not `KINDS`: no
# family's height band ever draws one. An apple or a cherry; a citrus or an avocado, denser and darker.
# Neither turns in autumn: the rows behind them are strips in the KN5 (`farm_rows.build`), which can't.
PLANTED = {"orchard_tree": Kind(3.1, 0.13, (5, 6), (12, 30), 0.3, 0.055, sprites.MYRTLE_CELLS, 0.8, 4, 1,
                                sprites.GREY_BARK),
           "orchard_evergreen": Kind(3.2, 0.15, (6, 8), (24, 50), 0.36, 0.07, sprites.MYRTLE_CELLS, 1.05, 4, 2,
                                     sprites.GREY_BARK)}
PLANTED_LOD_ENDS_M = (10.0, 22.0, 45.0)  # about 1.65 times further in game; only the first rows are models
# The street trees' own models, for the ones whose species a council names (`core.street_models`, which builds them).
STREET_MODELS = ("palm_feather", "palm_date", "palm_fan", "norfolk_pine", "plane_tree", "shade_tree", "evergreen_tree",
                 "jacaranda", "she_oak_tree", "oak_tree", "spruce")
DECIDUOUS = ("deciduous", "deciduous_small", "plane_tree", "shade_tree", "oak_tree")
MODEL_NAMES = (*KINDS, *VARIANTS, *STREET_MODELS)
# Which models suit trees of each height: (up to metres, {model: share}).
HEIGHT_BANDS = (
    (9.0, {"wattle": 0.6, "euc_young": 0.4}),
    (15.0, {"euc_young": 0.5, "euc_spread": 0.35, "wattle": 0.15}),
    (22.0, {"euc_spread": 0.55, "euc_tall": 0.35, "euc_young": 0.1}),
    (np.inf, {"euc_tall": 0.7, "euc_spread": 0.3}),
)
# The models that draw each tree family (`core.species`), by height in the same form. A family whose own
# models aren't built yet borrows the nearest ones that are (research/TREE_SPECIES.md section 6d): plantation
# eucalypt, she-oak, blackwood, snow gum, banksia and the highland conifers come in later batches.
_DRY = ((9.0, {"euc_young": 0.7, "wattle": 0.3}), (15.0, {"euc_young": 0.5, "euc_spread": 0.5}),
        (22.0, {"euc_spread": 0.6, "euc_tall": 0.4}), (np.inf, {"euc_tall": 0.7, "euc_spread": 0.3}))
_ROUGH = ((9.0, {"euc_young": 0.7, "wattle": 0.3}), (15.0, {"euc_young": 0.5, "euc_spread_rough": 0.5}),
          (22.0, {"euc_spread_rough": 0.6, "euc_tall_rough": 0.4}),
          (np.inf, {"euc_tall_rough": 0.7, "euc_spread_rough": 0.3}))
# A crown taller than a small species grows is something else standing in it (an emergent eucalypt over
# tea-tree, a blackwood among wattles), and drawing it as the small model would hit Tree FX's 3x scale.
_ACACIA = ((18.0, {"wattle": 1.0}), (np.inf, {"myrtle": 1.0}))
_SHRUB = ((16.0, {"tea_tree": 1.0}), (np.inf, {"euc_tall_rough": 1.0}))
# Every family has a band for short trees and one for tall ones, so no tree is drawn by a model it would sit at
# the 0.3 or 3x size clip of. The rainforest's understorey (under 10 m) is a small dense crown, and a crown over
# 40 m in rainforest or blackwood is an emergent wet-forest eucalypt (myrtle reached 59 m on the Lyell).
_MYRTLE = ((10.0, {"wattle": 1.0}), (40.0, {"myrtle": 1.0}), (np.inf, {"euc_wet": 1.0}))
_DECIDUOUS = ((9.0, {"deciduous_small": 1.0}), (np.inf, {"deciduous": 1.0}))
_PINE = ((12.0, {"pine_young": 1.0}), (np.inf, {"pine": 1.0}))
FAMILY_BANDS = {
    "dry_smooth": _DRY,
    "dry_rough": _ROUGH,
    "snow_gum": ((9.0, {"euc_young": 1.0}), (np.inf, {"euc_spread": 0.8, "euc_young": 0.2})),
    "wet": ((12.0, {"euc_young": 1.0}), (15.0, {"euc_tall_rough": 1.0}),
            (28.0, {"euc_tall_rough": 0.6, "euc_wet": 0.4}), (np.inf, {"euc_wet": 1.0})),
    "rainforest": _MYRTLE,
    "conifer": _PINE,
    "tea_tree": _SHRUB,
    "wattle": _ACACIA,
    # A dense, dark crown when grown.
    "blackwood": ((12.0, {"wattle": 1.0}), (35.0, {"myrtle": 1.0}), (np.inf, {"euc_wet": 1.0})),
    "she_oak": _ACACIA,
    "banksia": _SHRUB,
    "regrowth": ((9.0, {"wattle": 0.5, "euc_young": 0.5}), (np.inf, {"euc_young": 0.7, "euc_spread": 0.3})),
    "pine": _PINE,
    "plantation_euc": ((25.0, {"euc_young": 1.0}), (np.inf, {"euc_tall": 1.0})),
    "willow": _DECIDUOUS,  # willows turn yellow and drop their leaves too
    "mallee": ((np.inf, {"euc_young": 1.0}),),  # a low eucalypt until mallee has its own multi-stemmed model
    # Broadleaves without a look of their own (`species.street_look`): a council's unnamed evergreen draws as the
    # myrtle's dense domed crown from low down, and a young one (up to 9 m: the myrtle can't go lower at the 0.3 size
    # clip) as the wattle's small rounded one. A street tree of unknown species is mostly broadleaf, with a share of
    # gums (an estimate of Hobart's mix: its layer names no species). Those broadleaves are drawn as deciduous: the
    # council's Street Tree Strategy (2017) puts native trees at 12% and gives no deciduous share, so 70% is an estimate.
    "broadleaf": ((9.0, {"wattle": 1.0}), (np.inf, {"myrtle": 1.0})),
    "deciduous": _DECIDUOUS,
    "street": ((9.0, {"deciduous_small": 0.7, "wattle": 0.3}), (np.inf, {"deciduous": 0.7, "euc_spread": 0.3})),
    # The tropical savanna (`core.savanna`): mostly spreading crowns, and small trees below them.
    "savanna_rough": ((15.0, {"euc_spread_rough": 0.8, "euc_young": 0.2}),
                      (np.inf, {"euc_spread_rough": 0.6, "euc_tall_rough": 0.4})),
    "savanna_smooth": ((15.0, {"euc_spread": 0.8, "euc_young": 0.2}), (np.inf, {"euc_spread": 0.6, "euc_tall": 0.4})),
    "savanna_low": ((np.inf, {"euc_young": 0.6, "wattle": 0.4}),),
    # Europe's woods and hedgerows (`core.woods`).
    "oak": ((7.0, {"deciduous_small": 1.0}), (np.inf, {"oak_tree": 1.0})),
    "spruce": ((6.0, {"pine_young": 1.0}), (np.inf, {"spruce": 1.0})),
    # Street trees with a look of their own (`species.street_look`): one model at every height, 3 to 27 m.
    **{look: ((np.inf, {name: 1.0}),) for look, name in {
        "palm_feather": "palm_feather", "palm_date": "palm_date", "palm_fan": "palm_fan", "norfolk_pine": "norfolk_pine",
        "plane": "plane_tree", "shade_tree": "shade_tree", "upright": "shade_tree", "evergreen": "evergreen_tree",
        "fig": "evergreen_tree", "jacaranda": "jacaranda", "poinciana": "jacaranda",
        "street_she_oak": "she_oak_tree"}.items()},
}
# How wide a look's crown is drawn against its model's own (`street_width`). From the crowns Sydney, the Gold Coast and
# Adelaide measured (Dec 2026), as a share of the tree's height: pears 0.43 and poplars 0.5 where other shade trees are
# 0.7 to 0.9, figs 1.0 where other evergreens are 0.5 to 0.86, poincianas a little wider than jacarandas.
STREET_WIDTH = {"upright": 0.55, "fig": 1.45, "poinciana": 1.1}
# A palm's crown hardly grows once it has a trunk, so a tall one's is drawn narrower for its height, and a young one's
# wider: by its size to this power.
PALM_WIDTH_POWER = -0.5
PALMS = ("palm_feather", "palm_date", "palm_fan")
SIZE_CLIP = (0.3, 3.0)  # a tree's scale against its model's own height (trees.txt `size`)
# Every model a track ships costs draw calls and memory, about 0.3% of frame rate each (the gaming PC's 4 against
# 12 models), whether it draws thousands of trees or five. So a model drawn by fewer than FOLD_SHARE of a track's
# trees (and fewer than FOLD_MIN on any track) draws them as the first of FOLD_INTO that stays: the family's
# other outline first, then the same outline with the other bark. Nothing looks like a pine, so it never folds, and a
# deciduous tree only folds into the other deciduous model, or it would stay green all year.
FOLD_SHARE, FOLD_MIN = 0.002, 10
FOLD_INTO = {
    "euc_tall": ("euc_spread", "euc_tall_rough", "euc_spread_rough", "euc_wet", "euc_young"),
    "euc_spread": ("euc_tall", "euc_spread_rough", "euc_tall_rough", "euc_young"),
    "euc_tall_rough": ("euc_spread_rough", "euc_tall", "euc_wet", "euc_spread"),
    "euc_spread_rough": ("euc_tall_rough", "euc_spread", "euc_tall", "euc_young"),
    "euc_young": ("euc_spread", "euc_spread_rough", "euc_tall", "euc_tall_rough", "wattle"),
    "euc_wet": ("euc_tall_rough", "euc_tall"),
    "wattle": ("tea_tree", "euc_young", "myrtle"),
    "tea_tree": ("wattle", "euc_young"),
    "myrtle": ("euc_spread", "euc_spread_rough", "wattle"),
    "deciduous": ("deciduous_small",),
    "deciduous_small": ("deciduous",),
    "pine_young": ("pine",),  # only where the clip allows: a handful of 10-12 m pines among grown ones
    # A palm only looks like another palm, and nothing looks like a Norfolk Island pine. Not into the date palm: its trunk is
    # thicker than a place kept for another palm allows (`street_trunks`).
    "palm_feather": ("palm_fan",),
    "palm_fan": ("palm_feather",),
    "palm_date": ("palm_feather", "palm_fan"),
    "plane_tree": ("shade_tree", "deciduous"),
    "shade_tree": ("plane_tree", "deciduous"),
    "evergreen_tree": ("myrtle", "wattle"),
    "jacaranda": ("evergreen_tree", "myrtle", "wattle"),
    "she_oak_tree": ("tea_tree", "evergreen_tree"),
    "oak_tree": ("shade_tree", "plane_tree", "deciduous"),
    "spruce": ("pine", "pine_young"),
}


def _path(start, direction, length, n, rng, upcurve):
    pts, d = [np.asarray(start, float)], _unit(direction)
    for _ in range(n):
        d = _unit(d + UP * upcurve + rng.normal(0, 0.06, 3))
        pts.append(pts[-1] + d * length / n)
    return np.array(pts)


def _at(points, radii, f):
    """Point and radius a share `f` of the way along a polyline (by vertex count, near enough)."""
    x = f * (len(points) - 1)
    i = min(int(x), len(points) - 2)
    w = x - i
    return points[i] * (1 - w) + points[i + 1] * w, radii[i] * (1 - w) + radii[i + 1] * w


# Tree FX stands a trunk's middle on the ground, so on a bank its downhill side needs wood under it, or the flat end
# shows in the air. A cutting's face where trees stand is 2.2 to 1 at its steepest, nearly always.
FOOT_M = 0.4  # wood below the ground at least
FOOT_SLOPE = 2.2
ROOT_FLARE = 1.25


def _foot(kind: Kind) -> float:
    """How far the trunk goes on below the ground, in model metres."""
    return max(FOOT_M, FOOT_SLOPE * ROOT_FLARE * kind.radius)


def skeleton(kind: Kind, rng: np.random.Generator):
    """Branches [(points, radii, depth)] and leaf clusters [(centre, outward)] in model metres."""
    h = kind.height
    top = 0.82 * h
    n = 10
    ys = np.r_[-_foot(kind), np.linspace(0.0, top, n)]
    lean = rng.normal(0, 0.025, 2)
    wig = np.cumsum(rng.normal(0, 0.04 * h / n, (len(ys), 2)), axis=0) * 0.3
    trunk = np.column_stack([lean[0] * ys + wig[:, 0], ys, lean[1] * ys + wig[:, 1]])
    trunk[:, [0, 2]] -= trunk[1, [0, 2]]  # base centred on the origin
    trunk[0, [0, 2]] = 0.0  # and straight down from there
    r_trunk = kind.radius * (1 - 0.75 * np.clip(ys / top, 0, 1))
    r_trunk[:2] *= ROOT_FLARE
    branches = [(trunk, r_trunk, 0)]
    clusters = [(trunk[-1] + rng.normal(0, 0.4, 3) * [1, 0.3, 1], _unit(UP + rng.normal(0, 0.3, 3)))
                for _ in range(3)]

    k = int(rng.integers(*kind.limbs))
    heights = np.sort(rng.uniform(kind.trunk * h, 0.78 * h, k))
    az0 = rng.uniform(0, 2 * np.pi)
    for i, y in enumerate(heights):
        az = az0 + i * 2.39996 + rng.normal(0, 0.3)  # golden angle, so limbs spread all round
        el = np.radians(rng.uniform(*kind.limb_angle))
        direction = np.array([np.sin(el) * np.cos(az), np.cos(el), np.sin(el) * np.sin(az)])
        f = np.clip((y + FOOT_M) / (top + FOOT_M), 0, 1)
        start, r_at = _at(trunk, r_trunk, f)
        rise = (y - kind.trunk * h) / max(h * (0.78 - kind.trunk), 1e-6)
        length = kind.limb_length * h * rng.uniform(0.75, 1.1) * (1 - 0.35 * rise)
        pts = _path(start, direction, length, 5, rng, 0.08)
        radii = r_at * 0.6 * (1 - 0.8 * np.linspace(0, 1, len(pts)))
        branches.append((pts, radii, 1))
        for f_tip in (0.75, 1.0):
            c, _ = _at(pts, radii, f_tip)
            clusters.append((c, _unit(np.r_[c[0], 0.3 * h, c[2]] - np.r_[0, 0, 0])))
        for _ in range(kind.twigs + int(rng.integers(0, 2))):
            f = rng.uniform(0.35, 0.9)
            p, r = _at(pts, radii, f)
            az2 = az + rng.choice([-1, 1]) * rng.uniform(0.5, 1.2)
            el2 = np.radians(rng.uniform(35, 70))
            d2 = np.array([np.sin(el2) * np.cos(az2), np.cos(el2), np.sin(el2) * np.sin(az2)])
            twig = _path(p, d2, length * rng.uniform(0.35, 0.55), 3, rng, 0.05)
            branches.append((twig, r * 0.55 * (1 - 0.8 * np.linspace(0, 1, len(twig))), 2))
            for f_leaf in (0.45, 0.75, 1.0):
                c, _ = _at(twig, np.zeros(len(twig)), f_leaf)
                clusters.append((c, _unit(np.r_[c[0], 0.3 * h, c[2]])))
    return branches, clusters


def conifer_skeleton(kind: Kind, rng: np.random.Generator):
    """A conifer's branches and leaf clusters: a straight leader to the top, and `kind.limbs` whorls of near-level
    branches (`limb_angle` from vertical) that shorten towards the top, so the crown is a cone."""
    h = kind.height
    top = 0.97 * h
    ys = np.r_[-_foot(kind), np.linspace(0.0, top, 12)]
    lean = rng.normal(0, 0.008, 2)
    trunk = np.column_stack([lean[0] * np.maximum(ys, 0), ys, lean[1] * np.maximum(ys, 0)])
    r_trunk = kind.radius * (1 - 0.9 * np.clip(ys / top, 0, 1))
    r_trunk[:2] *= ROOT_FLARE
    branches = [(trunk, r_trunk, 0)]
    clusters = [(trunk[-1].copy(), UP.copy())]
    lowest, highest = kind.trunk * h, 0.92 * h
    az0 = rng.uniform(0, 2 * np.pi)
    for w, y in enumerate(np.linspace(lowest, highest, int(rng.integers(*kind.limbs)))):
        rise = (y - lowest) / max(highest - lowest, 1e-6)  # 0 at the lowest whorl, 1 at the top
        length = kind.limb_length * h * (1 - 0.85 * rise) * rng.uniform(0.85, 1.1)
        per = 3 if rise < 0.7 else 2
        start, r_at = _at(trunk, r_trunk, np.clip((y + FOOT_M) / (top + FOOT_M), 0, 1))
        for k in range(per):
            az = az0 + w * 1.1 + k * 2 * np.pi / per + rng.normal(0, 0.25)
            el = np.radians(rng.uniform(*kind.limb_angle))
            direction = np.array([np.sin(el) * np.cos(az), np.cos(el), np.sin(el) * np.sin(az)])
            pts = _path(start, direction, length, 3, rng, 0.02)
            radii = max(r_at * 0.35, 0.03) * (1 - 0.85 * np.linspace(0, 1, len(pts)))
            # Built as twigs: thin, and left out of the farthest LOD, where the needles alone read as the crown.
            branches.append((pts, radii, 2))
            for f_leaf in (0.45, 0.75, 1.0):
                c, _ = _at(pts, radii, f_leaf)
                clusters.append((c, _unit(np.r_[c[0], 0.1 * h, c[2]])))
    return branches, clusters


def leaf_cards(clusters, kind: Kind, lod: int, rng: np.random.Generator, parts: _Parts) -> None:
    """Leaf-spray cards around each cluster, facing outwards, hanging a little below their twig."""
    per = max(1, round(kind.cards * LOD_CARDS[lod]))
    for c, out in clusters:
        for _ in range(per):
            s = kind.leaf_size * LOD_CARD_SCALE[lod] * rng.uniform(0.8, 1.2)
            normal = _unit(out + rng.normal(0, 0.8, 3))
            up = UP - normal * normal[1]
            up = _unit(up) if np.linalg.norm(up) > 0.2 else _unit(np.cross(normal, [1.0, 0.0, 0.0]))
            tilt = rng.uniform(-0.4, 0.4)
            right = np.cross(up, normal)
            up, right = up * np.cos(tilt) + right * np.sin(tilt), right * np.cos(tilt) - up * np.sin(tilt)
            centre = c + rng.normal(0, 0.35 * kind.leaf_size, 3) * [1, 0.6, 1] - up * s * 0.25
            centre[1] = max(centre[1], s * 0.6)
            u0, v0, u1, v1 = sprites.leaf_uv_cell(int(rng.choice(kind.leaf_cells)))
            hs = s / 2
            pos = np.array([centre - right * hs + up * hs, centre + right * hs + up * hs,
                            centre + right * hs - up * hs, centre - right * hs - up * hs])
            parts.add(pos, np.tile(normal, (4, 1)), np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]]),
                      np.array([[0, 1, 2], [0, 2, 3]]))


# A tree fern (soft tree fern, Dicksonia antarctica; the rough tree fern, Cyathea australis, stands in the same model):
# a thick fibrous trunk and one crown of long arching fronds. It isn't a `Kind`: it has no limbs or leaf cards, and it's
# placed by its own rules (`core.ferns`), never by a family's height band.
TREE_FERN = "tree_fern"
FERN_TRUNK_M, FERN_RADIUS_M = 2.0, 0.15  # the model's trunk: with its matted roots, about 0.3 m through
FROND_M, FROND_WIDTH_M = 2.5, 0.75
# Per LOD: trunk sides, fronds, segments along a frond, and how much wider the fewer fronds are drawn. The nearest LOD
# folds each frond down either side of its midrib, so one seen edge-on at eye level still shows.
FERN_LODS = ((8, 24, 4, 1.0), (6, 15, 3, 1.25), (4, 9, 2, 1.6))
FERN_LOD_ENDS_M = (25.0, 50.0, 75.0)  # shares of ten heights would end at 37 m, where the change to billboards shows


def _frond(crown: np.ndarray, azimuth: float, rise: float, length: float, width: float, segments: int, fold: bool,
           parts: _Parts) -> None:
    """A frond as a strip along an arch: it leaves the crown at `rise` radians above level and bends over to droop."""
    t = np.linspace(0, 1, segments + 1)
    fine = np.linspace(0, 1, 25)
    pitch = rise - 1.75 * fine  # radians: from rising to drooping, evenly along it
    step = length / 24
    r = np.r_[0, np.cumsum(np.cos(pitch[:-1]) * step)]
    y = np.r_[0, np.cumsum(np.sin(pitch[:-1]) * step)]
    out, side = np.array([np.cos(azimuth), 0, np.sin(azimuth)]), np.array([-np.sin(azimuth), 0, np.cos(azimuth)])
    mid = crown + np.interp(t, fine, r)[:, None] * out + np.interp(t, fine, y)[:, None] * UP
    p = np.interp(t, fine, pitch)[:, None]
    nrm = np.cos(p) * UP - np.sin(p) * out
    lanes = ((-1, 0.0), (0, 0.5), (1, 1.0)) if fold else ((-1, 0.0), (1, 1.0))
    pos, normals, uv = [], [], []
    for k, u in lanes:
        pos.append(mid + k * side * width / 2 - (abs(k) * 0.16 * width * nrm if fold else 0))
        normals.append(nrm + 0.35 * k * side)
        uv.append(np.column_stack([np.full(len(t), 0.01 + 0.98 * u), 0.004 + 0.992 * t]))
    n, tri = len(t), []
    for lane in range(len(lanes) - 1):
        for i in range(segments):
            a, b = lane * n + i, (lane + 1) * n + i
            tri += [[a, b, b + 1], [a, b + 1, a + 1]]
    parts.add(np.vstack(pos), np.vstack(normals), np.vstack(uv), np.array(tri))


def fern_model(seed: int = 5) -> TreeModel:
    """The tree fern's model, every LOD with the same trunk and the same outline of crown."""
    ys = np.array([-0.4, 0.0, 0.35, 0.5 * FERN_TRUNK_M, FERN_TRUNK_M])
    trunk = np.column_stack([0.05 * (ys / FERN_TRUNK_M) ** 2, ys, np.zeros(len(ys))])
    radii = FERN_RADIUS_M * np.array([1.3, 1.25, 1.0, 0.9, 1.0])
    lods = []
    for sides, fronds, segments, wider in FERN_LODS:
        rng = np.random.default_rng(seed)
        bark, leaves = _Parts(), _Parts()
        tube(trunk, radii, sides, bark, sprites.ROUGH_BARK)
        for i in range(fronds):
            old = i / max(fronds - 1, 1)  # 0 the youngest, upright in the middle; 1 the oldest, lowest
            _frond(trunk[-1], i * 2.39996 + rng.normal(0, 0.12), np.radians(76 - 62 * old + rng.normal(0, 4)),
                   FROND_M * (0.8 + 0.2 * old) * rng.uniform(0.92, 1.08), FROND_WIDTH_M * wider, segments,
                   segments == FERN_LODS[0][2], leaves)
        lods.append({"bark": bark.geometry(), "fronds": leaves.geometry()})
    return TreeModel(TREE_FERN, lods)


# Heath, scrub and gorse (`core.shrubs`): each model is a clump of several bushes, a low dome of upright leaf cards round
# a few thin stems. Like the tree fern they're no `Kind`: they're placed by their own rules, never by a height band.
HEATH_SHRUB, GORSE_SHRUB = "heath_shrub", "gorse_shrub"
MANUKA_SHRUB = "manuka_shrub"  # New Zealand's bush growing back: rounded and leafy
SHRUBS = {HEATH_SHRUB: (sprites.HEATH_CELL, 1.4, 1.2), GORSE_SHRUB: (sprites.GORSE_CELL, 2.0, 1.35),  # height, radius
          MANUKA_SHRUB: (0, 2.2, 2.0)}
# Per LOD: leaf cards, how much bigger they're drawn, stems, segments of a stem's round. There are up to a thousand clumps
# a kilometre near the road, so they're light.
SHRUB_LODS = ((40, 1.0, 5, 3), (20, 1.35, 0, 0), (9, 1.9, 0, 0))
# Where each LOD ends. Past the last, Tree FX draws a billboard, which leaves out all below the model's base: its skirt
# too, so on a slope grass shows under it (seen in game, Dec 2026). Far enough out that's too small to notice, and
# the last LOD is light enough to draw that far. In game (CSP 0.2.11) the change came about 1.65 times further out than
# these say: 60 m at about 100 m, 150 m at about 250 m.
SHRUB_LOD_ENDS_M = (20.0, 40.0, 150.0)
# Tree FX stands a model's base on the ground under its middle, whatever height the list gives, so on a slope a clump
# this wide would show daylight under its downhill side. A skirt of upright cards runs down past the base all round, by
# this share of the clump's height, out of sight in the ground where that's level.
SHRUB_SKIRT = 0.5
MANUKA_SKIRT = 1.6  # round and leafy below its base too, so on a steep face it may hang clear of the ground
SKIRT_AT = 0.72  # of the clump's radius: inside its rim, or the cards' ends stand apart from it as sprigs
SKIRT_CARDS = ((8, 0.6), (6, 0.75), (5, 0.9))  # per LOD, and the share of a card's width drawn: wider ones stick out


def skirt(name: str) -> float:
    """How far below its base the ground may fall away under a bush's downhill side, as a share of its height."""
    return MANUKA_SKIRT if name == MANUKA_SHRUB else SHRUB_SKIRT


# How far a bush's normals are lifted towards the sky, on top of its dome's. Headlights come level and the sun from above:
# lifted by 2, its near side takes a third as much of a level beam, and four times the light with the sun at 50 degrees
# behind it, where it was near black. In the game (Dartmoor, full beam, 12 m) that took a third to a half off the white on
# bushes up a bank, and little off one level with the road; 4 did hardly more than 2.
LIFTED = {GORSE_SHRUB: 2.0}
# Per LOD: leaf cards, and how much bigger they're drawn.
MANUKA_LODS = ((56, 1.05), (26, 1.5), (12, 2.15))
# Its lobes: where each stands and how wide and tall it is, as shares of the clump's radius and height.
MANUKA_LOBES = ((0.0, 0.0, 0.62, 1.0), (0.42, 0.08, 0.56, 0.8), (-0.3, 0.38, 0.58, 0.86), (-0.22, -0.42, 0.56, 0.7))
MANUKA_CARD_M = 0.8


def _manuka_model(seed: int) -> TreeModel:
    """A clump of mānuka and what grows with it: rounded lobes of many small leafy sprays, each standing up and out of its
    lobe and lit as the lobe is, all the way round it and below its base. Uphill the slope hides a part of it, downhill it
    reaches the ground, and it looks the same. Cards that faced straight out read as flat pads in the game."""
    _, height, radius = SHRUBS[MANUKA_SHRUB]
    lods = []
    for cards, wider in MANUKA_LODS:
        rng, leaves = np.random.default_rng(seed), _Parts()
        for i in range(cards):
            x, z, across, tall = MANUKA_LOBES[i % len(MANUKA_LOBES)]
            k, n = i // len(MANUKA_LOBES), -(-cards // len(MANUKA_LOBES))
            rise = 1 - 1.75 * (k + 0.5) / n  # from its top down, evenly over the ball, to well under its base
            a, level = i * 2.39996 + rng.normal(0, 0.25), np.sqrt(1 - rise ** 2)
            out = np.array([np.cos(a) * level, rise, np.sin(a) * level])
            size = MANUKA_CARD_M * wider * rng.uniform(0.8, 1.2)
            facing = a + rng.normal(0, 0.6)
            normal = _unit([np.cos(facing), rng.uniform(-0.1, 0.5), np.sin(facing)])
            up = _unit(UP - normal * normal[1])
            lean = rng.normal(0, 0.45)  # about its own normal, so no two sprays stand alike
            up = up * np.cos(lean) + np.cross(up, normal) * np.sin(lean)
            right, hs = np.cross(up, normal), size / 2
            wide = max(across * radius - 0.3 * size, 0.2)
            near = radius * (1.0 if rise > 0 else 1.0 + 0.6 * rise)  # they come together below, or daylight shows between them
            centre = (np.array([x * near, 0.0, z * near])
                      + out * [wide, max(tall * height - 0.5 * size, 0.2), wide] * rng.uniform(0.78, 1.0))
            u0 = (i % 5 == 2) * 0.5 + 0.005  # a broadleaf's leaves on one card in five
            u1 = u0 + 0.49
            pos = np.array([centre - right * hs + up * hs, centre + right * hs + up * hs,
                            centre + right * hs - up * hs, centre - right * hs - up * hs])
            # Its underside is lit from above too: nothing under a bush on a slope faces the ground.
            leaves.add(pos, np.tile(_unit([out[0], abs(out[1]) + 0.6, out[2]]), (4, 1)),
                       np.array([[u0, 0.01], [u1, 0.01], [u1, 0.99], [u0, 0.99]]), np.array([[0, 1, 2], [0, 2, 3]]))
        lods.append({"bush": leaves.geometry()})
    return TreeModel(MANUKA_SHRUB, lods)


def shrub_model(name: str, seed: int = 5) -> TreeModel:
    """A heath, gorse or mānuka clump, every LOD with the same outline."""
    if name == MANUKA_SHRUB:
        return _manuka_model(seed)
    cell, height, radius = SHRUBS[name]
    u0, u1 = (cell + 0.01) / 2, (cell + 0.99) / 2
    lift = LIFTED.get(name, 0.0)
    lods = []
    for (cards, wider, stems, sides), (skirts, across) in zip(SHRUB_LODS, SKIRT_CARDS):
        rng = np.random.default_rng(seed)
        bark, leaves = _Parts(), _Parts()
        for i in range(stems):
            a = i * 2.39996 + rng.normal(0, 0.3)
            tip = np.array([np.cos(a) * 0.55 * radius, 0.6 * height, np.sin(a) * 0.55 * radius])
            foot = tip * [0.35, 0, 0.35] - 0.15 * UP
            tube(np.array([foot, (foot + tip) / 2 + 0.05 * UP, tip]), np.array([0.025, 0.02, 0.01]), sides, bark,
                 sprites.GREY_BARK)
        for i in range(cards):
            rise = ((i + 0.5) / cards) ** 1.1  # its top's height on the dome, from the rim to the middle
            a = i * 2.39996 + rng.normal(0, 0.2)
            level = np.sqrt(1 - rise ** 2)
            size = 0.62 * height ** 0.5 * wider * rng.uniform(0.88, 1.12)
            facing = a + rng.normal(0, 0.5)
            normal = _unit([np.cos(facing), rng.uniform(0.0, 0.35), np.sin(facing)])
            up = _unit(UP - normal * normal[1])
            right = np.cross(up, normal)
            top = height * (0.45 + 0.55 * rise) * rng.uniform(0.86, 1.0)
            out = max(radius - size * 0.35, 0.3) * level * rng.uniform(0.75, 1.0)
            centre = np.array([np.cos(a) * out, max(top - size / 2, size / 2 - 0.12), np.sin(a) * out])
            hs = size / 2
            pos = np.array([centre - right * hs + up * hs, centre + right * hs + up * hs,
                            centre + right * hs - up * hs, centre - right * hs - up * hs])
            # Lit as the dome is, not as its cards stand.
            dome = _unit([np.cos(a) * level, 0.6 + rise + lift, np.sin(a) * level])
            leaves.add(pos, np.tile(dome, (4, 1)), np.array([[u0, 0.01], [u1, 0.01], [u1, 0.99], [u0, 0.99]]),
                       np.array([[0, 1, 2], [0, 2, 3]]))
        for i in range(skirts):
            a = 2 * np.pi * (i + 0.5) / skirts
            out, right = np.array([np.cos(a), 0.0, np.sin(a)]), np.array([-np.sin(a), 0.0, np.cos(a)])
            low, high = -SHRUB_SKIRT * height, 0.3 * height
            side = right * 0.5 * (high - low) * across
            inset = (u1 - u0) * (1 - across) / 2
            foot = out * SKIRT_AT * radius
            pos = np.array([foot - side + high * UP, foot + side + high * UP, foot + side + low * UP,
                            foot - side + low * UP])
            leaves.add(pos, np.tile(_unit(out + (0.6 + lift) * UP), (4, 1)),
                       np.array([[u0 + inset, 0.01], [u1 - inset, 0.01], [u1 - inset, 0.99], [u0 + inset, 0.99]]),
                       np.array([[0, 1, 2], [0, 2, 3]]))
        lods.append(({"bark": bark.geometry()} if stems else {}) | {"shrubs": leaves.geometry()})
    return TreeModel(name, lods)


@dataclass
class TreeModel:
    name: str
    lods: list[dict[str, Geometry]]  # material -> geometry, densest LOD first

    @property
    def box(self) -> tuple[float, float]:
        """(height, half-width) over every LOD: what positions are normalised by."""
        pos = np.vstack([g.pos for lod in self.lods for g in lod.values()])
        return float(pos[:, 1].max()), float(np.abs(pos[:, [0, 2]]).max())

    @property
    def triangles(self) -> list[int]:
        return [sum(len(g.tri) for g in lod.values()) for lod in self.lods]


def build_model(name: str, seed: int, kind: Kind | None = None) -> TreeModel:
    kind = kind or KINDS[name]
    rng = np.random.default_rng(seed)
    branches, clusters = (conifer_skeleton if kind.conifer else skeleton)(kind, rng)
    lods = []
    for lod, sides in enumerate(LOD_SIDES):
        bark, leaves = _Parts(), _Parts()
        for pts, radii, depth in branches:
            if sides[depth]:
                step = 2 if lod == 2 and depth == 0 else 1
                keep = np.r_[np.arange(0, len(pts) - 1, step), len(pts) - 1]
                tube(pts[keep], radii[keep], sides[depth], bark, kind.bark)
        leaf_cards(clusters, kind, lod, np.random.default_rng(seed * 10 + lod), leaves)
        lods.append({"bark": bark.geometry(), "leaves": leaves.geometry()})
    return TreeModel(name, lods)


def model(name: str, seed: int = 5) -> TreeModel:
    """One model by name: a kind is seeded by its place in KINDS, and a texture variant by its base's."""
    if name == TREE_FERN:
        return fern_model(seed)
    if name in SHRUBS:
        return shrub_model(name, seed)
    if name in PLANTED:
        return build_model(name, seed + 100 + list(PLANTED).index(name), PLANTED[name])
    if name in STREET_MODELS:
        from mapcreator.core import street_models  # it builds with this module's parts

        return street_models.build(name, seed)
    if name in VARIANTS:
        base, bark = VARIANTS[name]
        return build_model(name, seed + list(KINDS).index(base), replace(KINDS[base], bark=bark))
    return build_model(name, seed + list(KINDS).index(name))


@lru_cache(maxsize=len(STREET_MODELS))
def _street_size(name: str) -> tuple[float, float]:
    """A street model's own height and its trunk's radius, metres."""
    m = model(name)
    return m.box[0], trunk_radius(m)


def model_height(name: str) -> float:
    """A model's own height in metres: a street model's measured, any other's as its `Kind` gives it."""
    if name in STREET_MODELS:
        return _street_size(name)[0]
    return KINDS[VARIANTS[name][0] if name in VARIANTS else name].height


def street_width(looks: np.ndarray, size: np.ndarray) -> np.ndarray:
    """How much wider than its model each street tree is drawn, by its look (`species.street_look`) and its size against
    the model's; 1 for a family of the bush's."""
    looks, size = np.asarray(looks, dtype=object), np.asarray(size, float)
    out = np.array([STREET_WIDTH.get(k, 1.0) for k in looks], float)
    palms = np.isin(looks.astype(str), PALMS)
    out[palms] *= np.maximum(size[palms], 1e-6) ** PALM_WIDTH_POWER
    return out


def street_trunks(looks: np.ndarray, height: np.ndarray, widest: float = 1.0) -> np.ndarray:
    """The trunk's radius each street tree with a look of its own is drawn with at most, `widest` being its own width; 0
    for the bush's families, whose trunks `street_trees.TRUNK_PER_M` bounds."""
    looks, height = np.asarray(looks, dtype=object), np.asarray(height, float)
    out = np.zeros(len(height))
    for look in {k for k in looks.tolist() if k in FAMILY_BANDS}:
        name = next(iter(FAMILY_BANDS[look][0][1]))
        if name in STREET_MODELS:
            mine = looks == look
            own, radius = _street_size(name)
            size = np.clip(height[mine] / own, *SIZE_CLIP)
            out[mine] = radius * size * street_width(looks[mine], size) * widest
    return out


def reach_below(m: TreeModel, size: np.ndarray, below_m: float) -> np.ndarray:
    """How far from the trunk's middle anything of model `m` comes under `below_m` above its base, in metres, for each
    `size` it's drawn at (less its own `width`)."""
    pos = np.vstack([g.pos for g in m.lods[0].values()])
    order = np.argsort(pos[:, 1])
    far = np.maximum.accumulate(np.hypot(pos[order, 0], pos[order, 2]))
    size = np.asarray(size, float)
    k = np.searchsorted(pos[order, 1], below_m / np.maximum(size, 1e-6), side="right") - 1
    return np.where(k >= 0, far[np.maximum(k, 0)], 0.0) * size


def reach_between(m: TreeModel, size: float, low_m: float, high_m: float) -> float:
    """How far from the trunk's middle anything of model `m`, drawn at `size` (less its own `width`), comes between two
    heights above its base, in metres."""
    far = 0.0
    for g in m.lods[0].values():
        y, r = g.pos[g.tri, 1] * size, np.hypot(g.pos[:, 0], g.pos[:, 2])[g.tri] * size
        inside = (y.max(axis=1) > low_m) & (y.min(axis=1) < high_m)
        far = max(far, float(r[inside].max(initial=0.0)))
    return far


def library(seed: int = 5, names=MODEL_NAMES) -> dict[str, TreeModel]:
    """Models by name: every one, or just those in `names`."""
    return {name: model(name, seed) for name in names}


def fern_textures() -> dict[str, bytes]:
    """The tree fern's own texture, over the shared ones."""
    return {"fronds.dds": textures.to_dds(sprites.frond(), "DXT5", fill=sprites.solid_fill)}


def shrub_textures() -> dict[str, bytes]:
    """The bushes' own texture, over the shared ones."""
    return {"shrubs.dds": textures.to_dds(sprites.shrub_sprays(), "DXT5", fill=sprites.solid_fill)}


def bush_textures() -> dict[str, bytes]:
    """New Zealand's bushes' own texture, over the shared ones."""
    return {"bush.dds": textures.to_dds(sprites.bush_sprays(), "DXT5", fill=sprites.solid_fill)}


def street_textures() -> dict[str, bytes]:
    """The street models' own texture, over the shared ones."""
    from mapcreator.core import street_models

    return {"street.dds": textures.to_dds(street_models.atlas(), "DXT5", fill=sprites.solid_fill)}


def texture_files() -> dict[str, bytes]:
    """The shared atlases: every tree carries the same four files, byte for byte."""
    bark, bark_nm = sprites.bark_atlas()
    return {
        "bark.dds": textures.to_dds(bark, "DXT1"),
        "bark_nm.dds": textures.to_dds(bark_nm, "DXT1"),
        "leaves.dds": textures.to_dds(sprites.leaf_sprays(), "DXT5", fill=sprites.solid_fill),
        "leaves_nm.dds": textures.to_dds(sprites.flat_normal(), "DXT1"),
    }


# -- writing --------------------------------------------------------------------------

def mesh_file(lod: dict[str, Geometry], tex_names: list[str], tex_hashes: list[int],
              height: float, half_w: float) -> bytes:
    out = io.BytesIO()
    out.write(struct.pack("<iBi", 1, 0, len(tex_names)))
    for name, h in zip(tex_names, tex_hashes):
        b = name.encode("utf-8")
        out.write(struct.pack("<Ii", h, len(b)) + b)
    scale = np.array([half_w, height, half_w])
    for material, g in lod.items():
        if not len(g.tri):
            continue
        if len(g.pos) > 0xFFFF:
            raise ValueError(f"{material}: {len(g.pos)} vertices is over the 16-bit index limit")
        diffuse, normal = MATERIALS[material]
        out.write(struct.pack("<ii", tex_names.index(diffuse), tex_names.index(normal)))
        idx = g.tri[:, [0, 2, 1]].astype("<u2").ravel()  # stored the converter's way round
        out.write(struct.pack("<i", len(idx)) + idx.tobytes())
        v = np.zeros(len(g.pos), VERTEX)
        v["pos"] = g.pos / scale
        v["normal"] = g.nrm
        v["uv"] = g.uv
        t = tangents(g.pos, g.nrm, g.uv, g.tri)
        v["tangent"][:, :3] = np.clip(t * 127.5 + 127.5, 0, 255).astype(np.uint8)
        v["extra"] = (255, 255, 255, 0)
        out.write(struct.pack("<i", len(v)) + v.tobytes())
    width = _base_width(lod, height, half_w)
    if width is not None:
        out.write(struct.pack("<iif", -1, 4, width))
    return out.getvalue()


def _base_width(lod: dict[str, Geometry], height: float, half_w: float) -> float | None:
    """The trunk's half-width at its base, normalised by the model's half-width: the `.mesh` trailer."""
    scale = np.array([half_w, height, half_w])
    base = []
    for g in lod.values():
        if len(g.tri):
            m = (g.pos / scale).astype(np.float32).astype(float)  # as stored in the vertices
            base.append(m[(m[:, 1] < 0.002) & (np.abs(m[:, 0]) < 0.2) & (np.abs(m[:, 2]) < 0.2)])
    base = np.vstack(base) if base else np.zeros((0, 3))
    if not len(base):
        return None
    return float(min(base[:, 0].max(), base[:, 2].max(), -base[:, 0].min(), -base[:, 2].min()))


def trunk_radius(model: TreeModel) -> float:
    """The trunk's half-width at its base in the model's own metres, as its densest LOD's trailer gives it.
    Tree FX scales it by each tree's `size` and `width`."""
    height, half_w = model.box
    return (_base_width(model.lods[0], height, half_w) or 0.0) * half_w


# Under headlights at night the trees blew out white (mapcreator#45, the gaming PC's test). Only BRIGHTNESS moved
# it; with the rest lowered too, white pixels in the beam fell from 1.34% to 0.55% (Huon, euc_wet), 3.21% to 2.04%
# (Lyell, tea-tree) and 1.43% to 0.20% (Dalgarth, pine). Was 0.6, 1.0, 0.6, 1.0.
SHADING = {"SPECULAR": "0.2", "SUBSCATTERING": "0.3", "REFLECTIVITY": "0.2", "BRIGHTNESS": "0.6", "USE_AO_CHANNEL": "0"}
# Per model, on top of SHADING. Tea-tree was still a white wall at 0.6 (1.90% in the beam on the Lyell): its low,
# pale, fine crowns stand 3-10 m from the road, right in the beam, and fill it. At 0.4 it fell to 0.88% and still
# read right by day. euc_wet's grey bark (lighter by day than the stringybark brown) glared at 0.6: 0.22% to 0.79%
# on the Huon, 1.76% to 3.13% on Lady Wakehurst (mapcreator#62, the gaming PC's test).
MODEL_SHADING = {"tea_tree": {"BRIGHTNESS": "0.4"}, "euc_wet": {"BRIGHTNESS": "0.4"},
                 # Low and near the road, as tea-tree.
                 TREE_FERN: {"BRIGHTNESS": "0.4"},
                 # Low too, but at 0.4 heath was near black by day in shade, and in headlights both were lost in the
                 # dark (the gaming PC's test, Dec 2026).
                 HEATH_SHRUB: {"BRIGHTNESS": "0.6"},
                 # As heath, with little of the sky's light and shine: its cards went grey-blue and caught a pale gleam.
                 MANUKA_SHRUB: {"BRIGHTNESS": "0.65", "SPECULAR": "0.05", "REFLECTIVITY": "0.05"},
                 # With its normals lifted (`LIFTED`), it's 60 to 80% as bright as the ground by day, and 53% white on full
                 # beam from 12 m, as heath is (34 to 56%). At 0.9 it was a white blob (76%) (Dartmoor, Dec 2026).
                 GORSE_SHRUB: {"BRIGHTNESS": "0.65", "SPECULAR": "0.05", "REFLECTIVITY": "0.05"}}
# North of the equator the woods' own trees are lighter: at 0.6 they were 21 to 33% as bright as the grass at Snake Pass. At
# 0.9 they were 36 to 38% there and 66 to 79% on Dartmoor, with no white pixel in full beam (the gaming PC's test, 29 Dec
# 2026). In Australia and New Zealand they stay as they were judged there.
NORTH_BRIGHTNESS = dict.fromkeys(("deciduous", "deciduous_small", "oak_tree", "pine", "pine_young", "spruce"), "0.9")
# How far Tree FX turns a model's normals to a sphere's. A bush's lower half would then face the ground, and it was near
# black there; its own are a dome's, facing out and up (`shrub_model`).
MODEL_SPHERE = {HEATH_SHRUB: "0.2", GORSE_SHRUB: "0.0", MANUKA_SHRUB: "0.2"}  # gorse: a sphere's face the headlights
# How dark the blot Tree FX draws on the ground under a model is. Under a bush it shows between the stems.
MODEL_SHADOW = {GORSE_SHRUB: "0.5"}
# Models whose LODs end at distances of their own, not at shares of ten heights.
MODEL_LOD_ENDS_M = {TREE_FERN: FERN_LOD_ENDS_M, HEATH_SHRUB: SHRUB_LOD_ENDS_M, GORSE_SHRUB: SHRUB_LOD_ENDS_M,
                    MANUKA_SHRUB: SHRUB_LOD_ENDS_M,
                    **{name: PLANTED_LOD_ENDS_M for name in PLANTED}}


def tree_ini(height: float, half_w: float, mesh_names: list[str], model: str = "", north: bool = False) -> str:
    """The model's settings. LOD distances follow Content Manager's converter: the LODs share ten model heights,
    or `LOD_REACH_M` if that's less (LOD 0 ends 28-90 m out, the last 84-270 m). Past the last, Tree FX draws the
    tree as a baked billboard
    (CSP wiki, Tracks: Trees), the cheapest far tree, so the far scenery (`core.reach`, 600 m) is billboards.
    Billboards fade out at a far distance CSP sets in its own code; it isn't documented (docs/known-issues.md)."""
    sections = [
        ("BASIC", {"HEIGHT": f"{height:.3f}", "WIDTH": f"{2 * half_w:.3f}", "CACHE_RESOLUTION": "256,512",
                   "VERTICAL_OFFSET": "0"}),
        ("SHADING", SHADING | MODEL_SHADING.get(model, {})
         | ({"BRIGHTNESS": NORTH_BRIGHTNESS[model]} if north and model in NORTH_BRIGHTNESS else {})),
        ("NORMALS", {"BOOST": "0.9", "SPHERE": MODEL_SPHERE.get(model, "1.0")}),
        ("LEAVES", {"MULT": "20.0", "OFFSET": "0.0"}),
        ("FAKE_SHADOW", {"SIZE": "1.0", "OPACITY": MODEL_SHADOW.get(model, "1.0")}),
    ]
    last = min(height * 10, LOD_REACH_M)
    ends = MODEL_LOD_ENDS_M.get(model) or [last * (i + 1) / len(mesh_names) for i in range(len(mesh_names))]
    for i, (name, end) in enumerate(zip(mesh_names, ends, strict=True)):
        sections.append((f"LOD_{i}", {"MODEL": name, "DISTANCE": f"{end:.1f}"}))
    return package.ini(sections)


@lru_cache(maxsize=16)
def _texture_hash(data: bytes) -> int:
    """xxHash32 of a texture, never 0. Cached: every model carries the same atlases, and xxh32 is pure Python."""
    return xxh32(data) or 1


def written(model: TreeModel) -> list[dict[str, Geometry]]:
    """The model's LODs as its file has them: the leaf cards cut to the leaves. The model itself keeps its square cards,
    so its box, and with it every tree's size and place, is what it was."""
    return [{material: leaf_outline.trimmed(g, CARDS[material]) if material in CARDS and lod is not model.lods[-1] else g
             for material, g in lod.items()} for lod in model.lods]


def thinned(xy: np.ndarray, height: np.ndarray, edge_m: np.ndarray, rise: np.ndarray) -> np.ndarray:
    """Which trees the lighter trees keep: all within LIGHTER_KEEP_M of the road's edge (`edge_m`), and beyond it those with
    no taller one that's kept near them (LIGHTER_SPACING, by `rise`, how steeply the ground goes up to each from the road). So
    a forest keeps its edge and its tallest trees, low trees stay under tall ones, and a tree on its own always stays."""
    keep = np.ones(len(xy), bool)
    far = np.flatnonzero(edge_m > LIGHTER_KEEP_M)
    if not len(far):
        return keep
    level, rising = (np.interp(edge_m, (LIGHTER_KEEP_M, LIGHTER_SPACED_M), s) for s in (LIGHTER_SPACING, LIGHTER_SPACING_RISING))
    apart = (level + (rising - level) * np.interp(rise, LIGHTER_RISE, (0, 1))) * height
    tallest_first = np.argsort(-height, kind="stable")
    rank = np.empty(len(xy), np.int64)
    rank[tallest_first] = np.arange(len(xy))
    near = cKDTree(xy[far])
    for i in tallest_first:
        if keep[i]:
            j = far[near.query_ball_point(xy[i], max(LIGHTER_SPACING) * height[i])]
            j = j[rank[j] > rank[i]]
            keep[j[np.hypot(*(xy[j] - xy[i]).T) < apart[j]]] = False
    return keep


def model_bin(model: TreeModel, tex: dict[str, bytes], north: bool = False) -> bytes:
    """The model as a Tree FX `.bin`: tree.ini, one .mesh per LOD, and those of the textures its materials use. `north`: for
    a track north of the equator (`NORTH_BRIGHTNESS`)."""
    height, half_w = model.box
    used = {f for lod in model.lods for material in lod for f in MATERIALS[material]}
    names = sorted(used & set(tex))
    hashes = [_texture_hash(tex[n]) for n in names]
    meshes = [f"lod{i}.mesh" for i in range(len(model.lods))]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        def put(name, data):
            z.writestr(zipfile.ZipInfo(name, ZIP_DATE), data, compress_type=zipfile.ZIP_DEFLATED)

        put("tree.ini", tree_ini(height, half_w, meshes, model.name, north).encode("utf-8"))
        for mesh, lod in zip(meshes, written(model)):
            put(mesh, mesh_file(lod, names, hashes, height, half_w))
        for n in names:
            put(n, tex[n])
    return buf.getvalue()


# -- seasons --------------------------------------------------------------------------

# How much of the autumn colour the deciduous models wear through the year, by CSP's YEAR_PROGRESS (0 on 1 January, 1 on
# 31 December), southern hemisphere: green to mid-March (0.2), turned by late April (0.3), kept through winter and green
# again from late August (0.66) to the end of September (0.75). The dates are estimates, one set for the whole
# country. 0.75 is the strength in CSP's own example, which keeps the colour through the northern winter too. -1 is in
# that example as well, at no colour; we take it for a session without a date (to confirm in game).
# There is no bare winter look: CSP's docs say "currently trees won't lose leaves in winter" and offer no way to hide a
# tree by a condition. SEASON_WINTER whitens trees as snow does: only the trees above the snow line take it (`core.snow`).
AUTUMN = "MC_AUTUMN"
AUTUMN_LUT = ((-1, 0), (0, 0), (0.2, 0), (0.3, 0.75), (0.66, 0.75), (0.75, 0), (1, 0))
# North of the equator the same trees turn from early October (0.77) to early November (0.85), and are green again between
# mid-April (0.28) and mid-May (0.36): estimates too, for Britain.
AUTUMN_LUT_NORTH = ((-1, 0), (0, 0.75), (0.28, 0.75), (0.36, 0), (0.77, 0), (0.85, 0.75), (1, 0.75))
WINTER = "MC_WINTER"


def seasons(names: list[str], snowy: Sequence[str] = (), winter_lut: Sequence[tuple[float, float]] = (), north: bool = False
            ) -> tuple[list[tuple[str, dict[str, str]]], dict[str, str]]:
    """The seasons of a track with the models `names`: the config sections to put before [TREES] and the keys to add to
    it. The deciduous ones take the autumn colour, and the `snowy` ones, those that stand above the snow line, CSP's
    winter look by `winter_lut` (`core.snow.tree_lut`); nothing on a track with neither. In the form CSP documents
    (Tracks: Trees, "Seasonal conditions"): the condition for every tree, then the models it leaves alone with 0. So every
    other model, whatever it is, is listed, each under a key of its own: CSP's page lists several in one, but CSP 0.2.11
    takes only the first of them, and the other gums turned yellow (seen in game, Dec 2026). `north`: of the equator."""
    sections, keys = [], {}
    turning = [n for n in names if n in DECIDUOUS]
    autumn = AUTUMN_LUT_NORTH if north else AUTUMN_LUT
    for season, condition, taking, curve in (("AUTUMN", AUTUMN, turning, autumn), ("WINTER", WINTER, snowy, winter_lut)):
        if not taking:
            continue
        lut = "".join(f"|{x:g}={y:g}" for x, y in curve)
        sections.append(("CONDITION_...", {"NAME": condition, "INPUT": "YEAR_PROGRESS", "LUT": f"({lut}|)"}))
        keys[f"SEASON_{season}_0"] = condition
        keys |= {f"SEASON_{season}_{i}": f"{n}.bin, 0" for i, n in enumerate((n for n in names if n not in taking), 1)}
    return sections, keys


# -- placing --------------------------------------------------------------------------

def assign(height: np.ndarray, names: list[str], rng: np.random.Generator, bands=HEIGHT_BANDS) -> np.ndarray:
    """A model (index into `names`) for each tree, by its height."""
    height = np.asarray(height, dtype=float)
    out = np.zeros(len(height), dtype=np.int64)
    lower = -np.inf
    for upper, shares in bands:
        band = (height > lower) & (height <= upper)
        options = [n for n in shares if n in names]
        p = np.array([shares[n] for n in options])
        out[band] = [names.index(options[k]) for k in rng.choice(len(options), int(band.sum()), p=p / p.sum())]
        lower = upper
    return out


def assign_families(height: np.ndarray, families: np.ndarray, names: list[str],
                    rng: np.random.Generator) -> np.ndarray:
    """A model (index into `names`) for each tree, by its family (`FAMILY_BANDS`) and its height."""
    height, families = np.asarray(height, dtype=float), np.asarray(families, dtype=object)
    out = np.zeros(len(height), dtype=np.int64)
    for family in sorted(set(families.tolist())):
        mine = families == family
        out[mine] = assign(height[mine], names, rng, FAMILY_BANDS[family])
    return out


def fold_rare(model: np.ndarray, height: np.ndarray, names: list[str]) -> tuple[np.ndarray, dict[str, str]]:
    """`model` (indices into `names`) with each rarely drawn model's trees moved to the first model in its
    FOLD_INTO that stays, where that keeps every one of them within SIZE_CLIP; and which folded into which.
    It goes by counts alone, so the same trees always fold the same way."""
    model, height = np.asarray(model, dtype=np.int64).copy(), np.asarray(height, dtype=float)
    counts = np.bincount(model, minlength=len(names))
    rare = max(FOLD_MIN, FOLD_SHARE * len(model))
    stays = {names[i] for i in np.flatnonzero(counts >= rare)}
    folded = {}
    for i in np.flatnonzero((counts > 0) & (counts < rare)):
        mine = model == i
        for target in FOLD_INTO.get(names[i], ()):
            size = height[mine] / model_height(target)
            if target in stays and SIZE_CLIP[0] <= size.min() and size.max() <= SIZE_CLIP[1]:
                model[mine] = names.index(target)
                folded[names[i]] = target
                break
    return model, folded


def trees_txt(names: list[str], model: np.ndarray, pos: np.ndarray, angle: np.ndarray, size: np.ndarray,
              width: np.ndarray) -> str:
    # No comment lines. CSP 0.2.11 read "; Positions are ..." as a tree model's name, then loaded no trees at
    # all ("Tree manifest is missing"). Its docs name no comment character, and working lists have none.
    # Every tree gives its own size, width and angle; no extra randomness on top.
    lines = ["configure: size variance = 1, 1", "configure: width variance = 1, 1",
             "configure: angle variance = 0, 0"]
    for m, p, a, s, w in zip(model, pos, angle, size, width):
        lines.append(f"tree: {names[m]}.bin; pos={p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}; angle = {a:.0f}; "
                     f"size = {s:.3f}; width = {w:.3f}")
    return "\r\n".join(lines) + "\r\n"
