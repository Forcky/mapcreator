"""The street trees' own Tree FX models: palms, Norfolk Island pine, plane and other shade trees, evergreen street trees
and figs, jacaranda and she-oak (`species.street_look` says which council tree is drawn by which).

The bush's models (`treefx.KINDS`) are open crowns of hanging gum leaves and forest myrtles, and a palm or a plane drawn
as one of those is a different street. These are drawn only for a tree whose council names its species, so a track
without one doesn't carry them, and every unnamed tree looks as it did. The last two, `oak_tree` and `spruce`, are the
woods of Europe's (`core.woods`), and no street's.

Everything is made here in code, as the other models are, so there's no licensing question: the shapes are ours, from
general descriptions of the species, not a survey of any tree. All of them share one more texture (`atlas`), which no
other model carries.

Three ways of building a crown:
- **Fronds** (`_palm`): strips that arch out of the top of a trunk with no branches. A feather palm (bangalow, queen,
  royal, foxtail) has a dozen or so long ones above a green crownshaft; a date palm a great ball of them on a trunk 0.6 m
  thick; a fan palm (cabbage tree palm, Washingtonia) round leaves on stalks in a tight head.
- **Tiers** (`_tiers`): a Norfolk Island pine's level whorls of flat branches, with gaps between them, up a straight
  leader; and a spruce's, closer and hanging.
- **Lobes** (`_lobes`): a broad street crown as several rounded clumps on the ends of the limbs, each a shell of leaf
  cards facing out. A clump is full with far fewer cards than the bush's twigs need, so these are lighter than the models
  they stand in for (`tests/test_street_models.py`).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

from mapcreator.core import sprites
from mapcreator.core.treefx import STREET_MODELS, UP, TreeModel, _Parts, _unit, tube

GOLDEN = 2.39996  # radians: the golden angle, so branches and fronds spread all round

# -- the texture --------------------------------------------------------------------------------------------------------

ATLAS_SIZE = (1024, 512)
# Each cell's box in pixels: a frond hangs down its cell, stalk at the top (v = 0).
FEATHER, DATE, FAN, TIER, SHAFT, SHADE, EVERGREEN, FERNY, NEEDLES = (
    "feather", "date", "fan", "tier", "shaft", "shade", "evergreen", "ferny", "needles")
CELLS = {FEATHER: (0, 0, 128, 512), DATE: (128, 0, 256, 512), FAN: (256, 0, 512, 256), TIER: (256, 256, 384, 512),
         SHAFT: (384, 256, 512, 512), SHADE: (512, 0, 768, 256), EVERGREEN: (512, 256, 768, 512),
         FERNY: (768, 0, 1024, 256), NEEDLES: (768, 256, 1024, 512)}
GREENS = {FEATHER: (74.0, 104.0, 48.0), DATE: (70.0, 92.0, 52.0), FAN: (78.0, 104.0, 56.0), TIER: (62.0, 92.0, 52.0),
          SHAFT: (112.0, 134.0, 72.0), SHADE: (76.0, 104.0, 54.0), EVERGREEN: (54.0, 82.0, 44.0),
          FERNY: (84.0, 112.0, 60.0), NEEDLES: (70.0, 90.0, 62.0)}
STALK = (112, 104, 66, 255)
SHAFT_MARGIN = 24  # pixels of the crownshaft's cell not used, all round


def uv_cell(name: str, inset: int = 2) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = CELLS[name]
    w, h = ATLAS_SIZE
    return (x0 + inset) / w, (y0 + inset) / h, (x1 - inset) / w, (y1 - inset) / h


def _green(name: str, shade: float, rng) -> tuple[int, int, int, int]:
    c = np.array(GREENS[name]) * shade * rng.uniform(0.96, 1.04, 3)
    c[1] = max(c[1], c[0] + sprites.MIN_LEAF_GREEN + 4)
    return tuple(int(v) for v in np.clip(c, 0, 255)) + (255,)


def _pinnate(d, w: int, h: int, name: str, rng, *, pairs: int, bare: float, sweep: float, thick: float) -> None:
    """A palm's feather leaf: narrow leaflets either side of a midrib, none on its stalk (`bare`, a share of it)."""
    for f in np.linspace(bare, 0.965, pairs):
        t = (f - bare) / (1 - bare)
        reach = 0.44 * w * (0.45 + 0.55 * np.sin(np.pi * min(t * 1.25 + 0.12, 1.0))) if t < 0.7 else 0.42 * w * (1.25 - t)
        for side in (-1, 1):
            a = np.pi / 2 - side * np.radians(sweep * (1 - 0.35 * t) + rng.normal(0, 3))
            sprites._leaf(d, w / 2, f * h, a, reach * rng.uniform(0.9, 1.06) / max(np.sin(np.radians(sweep)), 0.5),
                          h / pairs * thick, _green(name, rng.uniform(0.78, 1.2), rng), curve=0.06 * side)
    d.line([(w / 2, 0), (w / 2, 0.97 * h)], fill=STALK, width=max(int(0.03 * w), 2))


def _fan(d, w: int, h: int, rng) -> None:
    """A fan palm's leaf: a stalk down to the middle of the cell, and pleated segments round it, split at their tips."""
    cx, cy = w / 2, 0.5 * h
    for a in np.radians(np.linspace(-62, 242, 34)):
        reach = 0.44 * h * (1 - 0.1 * abs(np.cos(a)))
        sprites._leaf(d, cx, cy, a, reach * rng.uniform(0.9, 1.03), 0.085 * w, _green(FAN, rng.uniform(0.76, 1.2), rng),
                      curve=0.0)
    d.line([(cx, 0), (cx, cy)], fill=STALK, width=int(0.022 * w))


def _tier(d, w: int, h: int, rng) -> None:
    """A Norfolk Island pine's branch seen from above: close side shoots, each a rope of short scales, longest a third of
    the way out."""
    for f in np.linspace(0.05, 0.93, 21):
        reach = 0.45 * w * min(0.45 + 1.8 * f, 1.0) * (1.08 - 0.75 * f)
        for side in (-1, 1):
            a = np.pi / 2 - side * np.radians(rng.uniform(52, 62))
            n = 7
            for k in range(n):
                x, y = w / 2 + np.cos(a) * reach * k / n, f * h + np.sin(a) * reach * k / n
                sprites._leaf(d, x, y, a, reach / n * 1.9, 0.052 * h * (1 - 0.35 * k / n),
                              _green(TIER, rng.uniform(0.72, 1.25), rng), curve=0.0)
    d.line([(w / 2, 0), (w / 2, 0.93 * h)], fill=(96, 82, 62, 255), width=int(0.045 * w))


def _clump(d, size: int, name: str, rng, *, leaves: int, length: float, width: float, reach: float) -> None:
    """A rounded clump of overlapping leaves, dark ones first and light ones over them, with a ragged edge. `reach`: how far
    from the middle they go; far enough inside the cell that its corners can be cut off (`leaf_outline`)."""
    lumps = rng.uniform(0.86, 1.06, 9)
    for k in range(leaves):
        a, r = rng.uniform(0, 2 * np.pi), np.sqrt(rng.random())
        edge = (reach - length / 2) * np.interp(a, np.linspace(0, 2 * np.pi, 10), np.r_[lumps, lumps[0]])
        x, y = size * (0.5 + r * edge * np.cos(a)), size * (0.5 + r * edge * np.sin(a))
        lit = 0.62 + 0.5 * k / leaves + 0.12 * (0.5 - y / size)
        out = np.arctan2(y - 0.5 * size, x - 0.5 * size) + rng.normal(0, 0.9)
        sprites._leaf(d, x, y, out, size * length * rng.uniform(0.75, 1.2), size * width * rng.uniform(0.8, 1.15),
                      _green(name, lit * rng.uniform(0.86, 1.14), rng), curve=rng.uniform(-0.2, 0.2))


def _ferny(d, size: int, rng) -> None:
    """A jacaranda's foliage: small twice-divided leaves fanning out of the twig, the light showing through them."""
    for k in range(30):
        a = rng.uniform(0, 2 * np.pi)
        r0 = size * rng.uniform(0.0, 0.16)
        x, y = size / 2 + r0 * np.cos(a), size / 2 + r0 * np.sin(a)
        length, bend = size * rng.uniform(0.25, 0.33), rng.normal(0, 0.5)
        shade = 0.68 + 0.5 * k / 30
        for t in np.linspace(0.12, 1, 13):
            b = a + bend * t
            px, py = x + np.cos(b) * length * t, y + np.sin(b) * length * t
            for side in (-1, 1):
                sprites._leaf(d, px, py, b + side * 1.15, size * 0.075 * (1.15 - 0.6 * t), size * 0.021,
                              _green(FERNY, shade * rng.uniform(0.85, 1.15), rng), curve=0.0)


def _needles(d, size: int, rng) -> None:
    """A she-oak's foliage: long fine branchlets hanging in tufts."""
    for k in range(230):
        a = rng.uniform(0, 2 * np.pi)
        r = np.sqrt(rng.random())
        x, y = size * (0.5 + 0.36 * r * np.cos(a)), size * (0.34 + 0.27 * r * np.sin(a))
        way = np.pi / 2 + (x / size - 0.5) * 1.5 + rng.normal(0, 0.22)
        sprites._leaf(d, x, y, way, size * rng.uniform(0.2, 0.34), size * 0.0125,
                      _green(NEEDLES, (0.66 + 0.5 * k / 230) * rng.uniform(0.86, 1.14), rng),
                      curve=rng.uniform(-0.15, 0.15))


@lru_cache(maxsize=1)
def atlas(seed: int = 37) -> Image.Image:
    """The street models' own texture (`CELLS`)."""
    ss = sprites.SUPERSAMPLE
    out = Image.new("RGBA", ATLAS_SIZE, (0, 0, 0, 0))
    for i, (name, (x0, y0, x1, y1)) in enumerate(CELLS.items()):
        rng = np.random.default_rng((seed, i))  # each cell from its own, so one can change without the others
        w, h = (x1 - x0) * ss, (y1 - y0) * ss
        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        if name == FEATHER:
            _pinnate(d, w, h, name, rng, pairs=36, bare=0.08, sweep=58, thick=0.85)
        elif name == DATE:
            _pinnate(d, w, h, name, rng, pairs=50, bare=0.1, sweep=44, thick=0.95)
        elif name == FAN:
            _fan(d, w, h, rng)
        elif name == TIER:
            _tier(d, w, h, rng)
        elif name == SHAFT:  # a palm's crownshaft: smooth and green, a little streaked along it
            m = SHAFT_MARGIN * ss // 2  # clear of the cells beside it, which the smaller mips would mix it into
            for x in range(m, w - m, 4):
                d.rectangle([x, m, x + 3, h - m], fill=_green(name, rng.uniform(0.9, 1.08), rng))
        elif name == FERNY:
            _ferny(d, w, rng)
        elif name == NEEDLES:
            _needles(d, w, rng)
        else:
            broad = name == SHADE
            _clump(d, w, name, rng, leaves=400 if broad else 260, length=0.082 if broad else 0.105,
                   width=0.056 if broad else 0.05, reach=0.4 if broad else 0.42)
        out.paste(sprites._downsample(img, (x1 - x0, y1 - y0)), (x0, y0))
    return sprites.solid_fill(out)


# -- the shapes ---------------------------------------------------------------------------------------------------------

def _strip(at: np.ndarray, azimuth: float, rise: float, bend: float, length: float, width: float, segments: int,
           fold: float, cell: str, parts: _Parts, stalk: float = 1.0) -> None:
    """A leaf or a flat branch as a strip: it leaves `at` at `rise` radians above level and turns down by `bend` along it.
    `fold`: how far its edges hang below its midrib, a share of its width; with it, one seen edge-on still shows.
    `stalk`: the width it starts at, a share of its own."""
    t = np.linspace(0, 1, segments + 1)
    fine = np.linspace(0, 1, 25)
    pitch = rise - bend * fine
    r = np.r_[0, np.cumsum(np.cos(pitch[:-1]))] * length / 24
    y = np.r_[0, np.cumsum(np.sin(pitch[:-1]))] * length / 24
    out, side = np.array([np.cos(azimuth), 0, np.sin(azimuth)]), np.array([-np.sin(azimuth), 0, np.cos(azimuth)])
    mid = at + np.interp(t, fine, r)[:, None] * out + np.interp(t, fine, y)[:, None] * UP
    p = np.interp(t, fine, pitch)[:, None]
    nrm = np.cos(p) * UP - np.sin(p) * out
    u0, v0, u1, v1 = uv_cell(cell)
    wide = (width / 2 * np.where(t > 0, 1.0, stalk))[:, None]
    lanes = (-1, 0, 1) if fold else (-1, 1)
    pos, normals, uv = [], [], []
    for k in lanes:
        pos.append(mid + k * side * wide - abs(k) * fold * 2 * wide * nrm)
        normals.append(nrm + 0.5 * k * side)
        uv.append(np.column_stack([np.full(len(t), u0 + (u1 - u0) * (k + 1) / 2), v0 + (v1 - v0) * t]))
    n, tri = len(t), []
    for lane in range(len(lanes) - 1):
        for i in range(segments):
            a, b = lane * n + i, (lane + 1) * n + i
            tri += [[a, b, b + 1], [a, b + 1, a + 1]]
    parts.add(np.vstack(pos), np.vstack(normals), np.vstack(uv), np.array(tri))


@dataclass(frozen=True)
class Palm:
    trunk: float  # metres to where the fronds leave it
    radius: float  # the trunk's, metres
    base: float  # how much wider it is at the ground
    bark: int
    cell: str
    fronds: tuple[int, int, int]  # per LOD
    length: float
    width: float
    rise: tuple[float, float]  # degrees above level: the youngest frond, upright in the middle, and the oldest
    bend: float  # radians it turns down along its length
    segments: tuple[int, int, int] = (4, 3, 2)
    fold: float = 0.22
    shaft: float = 0.0  # metres of green crownshaft below the fronds
    swell: float = 0.0  # how much wider the trunk is just under the fronds, where a date palm's old stalks are


def _palm(name: str, p: Palm, seed: int) -> TreeModel:
    ys = np.array([-0.4, 0.0, 0.06, 0.2, 0.84, 0.95, 1.0]) * np.array([1, 1, *[p.trunk] * 5])
    lean = 0.006 * p.trunk * (np.clip(ys, 0, None) / p.trunk) ** 2
    trunk = np.column_stack([lean, ys, np.zeros(len(ys))])
    radii = p.radius * np.array([p.base, p.base, 0.5 * (1 + p.base), 1.0, 0.92, 0.92 + p.swell, 0.9 + 0.5 * p.swell])
    top = trunk[-1]
    lods = []
    for lod, sides in enumerate((8, 6, 4)):
        rng = np.random.default_rng(seed)
        bark, leaves = _Parts(), _Parts()
        keep = np.arange(len(ys)) if lod < 2 else np.array([0, 1, 6])
        tube(trunk[keep], radii[keep], sides, bark, p.bark)
        if p.shaft:
            green = _Parts()
            tube(np.array([top - [0, 0.1, 0], top + [0, 0.45 * p.shaft, 0], top + [0, p.shaft, 0]]),
                 p.radius * np.array([1.15, 1.05, 0.6]), sides, green)
            g = green.geometry()
            u0, v0, u1, v1 = uv_cell(SHAFT, SHAFT_MARGIN)
            t = (g.pos[:, 1] - g.pos[:, 1].min()) / np.ptp(g.pos[:, 1])
            around = np.linspace(0, 1, sides + 1)
            leaves.add(g.pos, g.nrm, np.column_stack([u0 + (u1 - u0) * np.tile(around, 3), v0 + (v1 - v0) * t]), g.tri)
        n = p.fronds[lod]
        wider = (p.fronds[0] / n) ** 0.6
        crown = top + UP * p.shaft
        for i in range(n):
            old = i / max(n - 1, 1)  # 0 the youngest, 1 the oldest
            rise = np.radians(p.rise[0] + (p.rise[1] - p.rise[0]) * old + rng.normal(0, 5))
            _strip(crown - UP * 0.35 * old * p.radius, i * GOLDEN + rng.normal(0, 0.15), rise,
                   p.bend * rng.uniform(0.85, 1.15), p.length * (0.78 + 0.22 * old) * rng.uniform(0.92, 1.08),
                   p.width * wider, p.segments[lod], p.fold if lod < 2 else 0.0, p.cell, leaves)
        lods.append({"bark": bark.geometry(), "street": leaves.geometry()})
    return TreeModel(name, lods)


@dataclass(frozen=True)
class Spire:
    """Whorls of flat branches up a straight leader. As many whorls in every LOD, so its outline doesn't change; fewer
    branches in each, drawn wider."""

    tiers: int = 14
    branches: tuple = ((5, 2), (4, 1), (4, 1))  # per LOD: in a whorl, and segments along each
    height: float = 9.8
    reach: float = 0.165  # the lowest whorl's, a share of the height
    radius: float = 0.17  # the trunk's, metres
    foot: float = 0.15  # how high the lowest whorl is, a share of the height
    wide: float = 0.72  # a branch's width, a share of its length
    rise: float = -4.0  # degrees above level the lowest branches leave the trunk at
    bend: float = -0.35  # radians a branch turns down along its length; below 0, up
    fold: float = -0.2
    lift: float = 38.0  # degrees more that the highest leave it at


SPIRES = {
    "norfolk_pine": Spire(),
    # A plantation's spruce: a full, narrow cone from near the ground, its branches hanging and turned up at their ends.
    "spruce": Spire(18, ((5, 2), (4, 1), (4, 1)), 18.0, 0.185, 0.2, 0.06, 1.25, -42.0, -0.35, 0.2, 14.0),
}


def _tiers(name: str, spire: Spire, seed: int) -> TreeModel:
    h = spire.height
    ys = np.r_[-0.4, np.linspace(0.0, 0.985 * h, 6)]
    trunk = np.column_stack([np.zeros(len(ys)), ys, np.zeros(len(ys))])
    radii = spire.radius * (1 - 0.93 * np.clip(ys / h, 0, 1))
    radii[:2] *= 1.2
    lods = []
    for lod, (branches, segments) in enumerate(spire.branches):
        rng = np.random.default_rng(seed)
        bark, leaves = _Parts(), _Parts()
        keep = np.arange(len(ys)) if lod < 2 else np.array([0, 1, 6])
        tube(trunk[keep], radii[keep], (8, 6, 4)[lod], bark, sprites.GREY_BARK)
        for w in range(spire.tiers):
            f = w / (spire.tiers - 1)  # 0 the lowest whorl
            y = h * (spire.foot + (0.96 - spire.foot) * f ** 0.95)
            reach = spire.reach * h * (1 - f) ** 0.85 + 0.035 * h
            turn = rng.uniform(0, 2 * np.pi)
            for k in range(branches):
                _strip(np.array([0, y, 0]), turn + 2 * np.pi * k / branches + rng.normal(0, 0.08),
                       np.radians(spire.rise + spire.lift * f ** 2 + rng.normal(0, 3)), spire.bend, reach * rng.uniform(0.94, 1.06),
                       reach * spire.wide * (spire.branches[0][0] / branches) ** 0.7, segments, spire.fold if lod < 2 else 0.0, TIER,
                       leaves)
        for a in (0.0, np.pi / 2, np.pi, 1.5 * np.pi)[:4 if lod == 0 else 2]:  # the leader's upright tip
            _strip(np.array([0, 0.93 * h, 0]), a, np.radians(80), 0.0, 0.075 * h, 0.05 * h, 1, 0.0, TIER, leaves)
        lods.append({"bark": bark.geometry(), "street": leaves.geometry()})
    return TreeModel(name, lods)


# Leaf cards left out, as others stand in front of them from every side: each one drawn costs the graphics card its leaves'
# pixels again, behind the ones that show.
BURIED = 0.5  # nearer than this to a clump's middle, a share of its radius
INWARD = -0.5  # on the side of its own clump towards the crown's middle: the cosine from straight out. Not in the last LOD,
# whose few cards show gaps without them


@dataclass(frozen=True)
class Crown:
    height: float
    clear: float  # share of the height where the limbs leave the trunk
    radius: float  # the trunk's, metres
    bark: int
    cell: str
    lobes: tuple  # rings of clumps up the crown: (how many, then as shares of the height: how high, how far out, radius)
    cards: tuple[int, int, int]  # leaf cards on each clump, per LOD
    card: float  # a card's size at the nearest LOD, a share of its clump's radius
    flat: float = 0.8  # a clump's height to its width
    droop: float = 0.0  # 1: every card hangs upright; 0: it faces out from its clump


def _lobes(name: str, c: Crown, seed: int) -> TreeModel:
    h = c.height
    rng = np.random.default_rng(seed)
    fork = c.clear * h
    lobes = []
    for ring, (n, up, out, size) in enumerate(c.lobes):
        for i in range(n):
            a = ring * 0.9 + 2 * np.pi * i / n + rng.normal(0, 0.16)
            r = out * h * rng.uniform(0.88, 1.12)
            lobes.append((np.array([r * np.cos(a), h * (up + rng.normal(0, 0.018)), r * np.sin(a)]),
                          size * h * rng.uniform(0.9, 1.1)))
    middles, sizes = np.array([at for at, _ in lobes]), np.array([size for _, size in lobes])
    middle = np.array([0, h * (c.clear + 0.45 * (1 - c.clear)), 0])
    crooked = rng.normal(0, 0.006 * h, 2)
    last = max(at[1] for at, _ in lobes)
    ys = np.r_[-0.4, 0.0, 0.5 * fork, fork, 0.5 * (fork + last), last]
    trunk = np.column_stack([crooked[0] * np.clip(ys / fork, 0, 1.5), ys, crooked[1] * np.clip(ys / fork, 0, 1.5)])
    trunk[:2, [0, 2]] = 0
    radii = c.radius * np.array([1.2, 1.2, 0.95, 0.85, 0.45, 0.12])
    lods = []
    for lod, sides in enumerate((8, 6, 5)):
        rng = np.random.default_rng((seed, lod))
        bark, leaves = _Parts(), _Parts()
        keep = np.arange(len(ys)) if lod < 2 else np.array([0, 1, 3, 5])
        tube(trunk[keep], radii[keep], sides, bark, c.bark)
        for at, size in lobes:
            if lod < 2 and np.hypot(at[0], at[2]) > 0.05 * h:  # a limb to the clump
                y0 = fork + 0.55 * max(at[1] - 0.75 * size - fork, 0) * 0.8
                start = np.array([np.interp(y0, ys, trunk[:, 0]), y0, np.interp(y0, ys, trunk[:, 2])])
                bow = start + (at - start) * [0.55, 0.42, 0.55]
                tube(np.array([start, bow, at]), c.radius * np.array([0.42, 0.3, 0.1]), 4 if lod == 0 else 3, bark,
                     c.bark)
        for at, size in lobes:
            n = c.cards[lod]
            s = size * c.card * (c.cards[0] / n) ** 0.42
            z = 1 - (np.arange(n) + 0.5) / n * 1.82  # round the clump from its top, but for the very bottom
            turn = rng.uniform(0, 2 * np.pi)
            for k in range(n):
                flat = np.sqrt(max(1 - z[k] ** 2, 0))
                a = turn + k * GOLDEN
                way = np.array([flat * np.cos(a), z[k], flat * np.sin(a)])
                centre = at + way * size * [1, c.flat, 1] * rng.uniform(0.62, 0.82)
                near = np.linalg.norm((centre - middles) / (sizes[:, None] * [1, c.flat, 1]), axis=1)
                hidden = (near < BURIED).any() or (lod < 2 and way @ _unit(at - middle + 1e-9) < INWARD)
                face = _unit(way + 0.35 * _unit(at - middle + 1e-9) + rng.normal(0, 0.28, 3))
                if c.droop:
                    face = _unit(face * [1, 1 - c.droop, 1] + 1e-6)
                up = UP - face * face[1]
                up = _unit(up) if np.linalg.norm(up) > 0.2 else _unit(np.cross(face, [1.0, 0.0, 0.0]))
                tilt = rng.uniform(-0.5, 0.5) * (1 - 0.7 * c.droop)
                right = np.cross(up, face)
                up, right = up * np.cos(tilt) + right * np.sin(tilt), right * np.cos(tilt) - up * np.sin(tilt)
                hs = s * rng.uniform(0.88, 1.12) / 2
                u0, v0, u1, v1 = uv_cell(c.cell)
                if rng.random() < 0.5:
                    u0, u1 = u1, u0
                if hidden:  # after its draws, so the others stay as they are
                    continue
                pos = np.array([centre - right * hs + up * hs, centre + right * hs + up * hs,
                                centre + right * hs - up * hs, centre - right * hs - up * hs])
                nrm = _unit(way + _unit(centre - middle))
                leaves.add(pos, np.tile(nrm, (4, 1)), np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]]),
                           np.array([[0, 1, 2], [0, 2, 3]]))
        lods.append({"bark": bark.geometry(), "street": leaves.geometry()})
    return TreeModel(name, lods)


PALMS = {
    "palm_feather": Palm(7.2, 0.13, 1.45, sprites.GREY_BARK, FEATHER, (17, 13, 10), 2.55, 0.95, (82, -12), 1.45,
                         shaft=0.8),
    "palm_date": Palm(7.1, 0.27, 1.15, sprites.GREY_BARK, DATE, (60, 36, 24), 2.95, 0.72, (86, -38), 0.85, (3, 2, 2),
                      swell=0.35),
    "palm_fan": Palm(8.6, 0.15, 1.45, sprites.GREY_BARK, FAN, (32, 22, 16), 1.5, 1.1, (84, -58), 0.75, (2, 2, 1), 0.12),
}
CROWNS = {
    # A plane: a clean pale trunk and a broad, full crown.
    "plane_tree": Crown(9.7, 0.24, 0.17, sprites.SMOOTH_BARK, SHADE,
                        ((6, 0.45, 0.24, 0.15), (5, 0.66, 0.19, 0.155), (3, 0.84, 0.075, 0.135)), (11, 7, 4), 1.12),
    # Figs, brush box, lilly pillies: a dense dark dome.
    "evergreen_tree": Crown(9.7, 0.2, 0.17, sprites.GREY_BARK, EVERGREEN,
                            ((6, 0.42, 0.2, 0.15), (5, 0.58, 0.18, 0.165), (3, 0.77, 0.08, 0.16)), (11, 7, 4), 1.05),
    # Jacaranda, poinciana: a low, wide, open umbrella of ferny leaves.
    "jacaranda": Crown(9.0, 0.24, 0.14, sprites.GREY_BARK, FERNY,
                       ((6, 0.52, 0.32, 0.16), (5, 0.72, 0.22, 0.165), (2, 0.87, 0.07, 0.14)), (13, 8, 4), 1.17, flat=0.65),
    # She-oak: a narrower crown of hanging grey-green needles.
    "she_oak_tree": Crown(9.7, 0.16, 0.13, sprites.GREY_BARK, NEEDLES,
                          ((5, 0.3, 0.14, 0.11), (5, 0.48, 0.14, 0.12), (4, 0.66, 0.1, 0.115), (3, 0.83, 0.045, 0.095)),
                          (11, 7, 4), 1.3, flat=1.05, droop=0.75),
    # A grown oak, ash or beech of a European wood or hedgerow: a deep crown from low down, in many clumps.
    "oak_tree": Crown(15.0, 0.16, 0.3, sprites.GREY_BARK, SHADE,
                      ((6, 0.33, 0.23, 0.125), (7, 0.52, 0.27, 0.13), (6, 0.71, 0.19, 0.13), (3, 0.87, 0.075, 0.11)),
                      (9, 6, 3), 1.15),
}
# The other shade trees (oak, elm, ash, celtis, pistachio): the plane's crown on darker bark. Not the rough column: under
# Tree FX's dimmed shading that reads near black (`treefx.KINDS`, the wet-forest eucalypt).
SAME_CROWN = {"shade_tree": ("plane_tree", sprites.GREY_BARK)}


def build(name: str, seed: int = 5) -> TreeModel:
    """One of `treefx.STREET_MODELS`."""
    if name in SAME_CROWN:
        base, bark = SAME_CROWN[name]
        return _lobes(name, replace(CROWNS[base], bark=bark), seed + STREET_MODELS.index(base))
    seed += STREET_MODELS.index(name)
    if name in PALMS:
        return _palm(name, PALMS[name], seed)
    return _tiers(name, SPIRES[name], seed) if name in SPIRES else _lobes(name, CROWNS[name], seed)
