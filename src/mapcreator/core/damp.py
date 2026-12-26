"""Damp road under wet forest: where it is, how much grip it takes, and how it looks.

Under rainforest and wet eucalypt forest a road that the sun hardly reaches stays damp long after the rain, with moss at
its edges and litter on it. No dataset maps that, so it's an estimate, and ATTRIBUTION.txt says so (`NOTE`).

**Where** (`plan`). A stretch is damp where both hold, tidied so that it never flips on and off:

- The vegetation map has wet forest or rainforest on at least WET_SHARE of the ground within WET_REACH_M (`wet_tasveg` and
  the others say which communities count). Those forests grow only where it rains a lot, so they stand in for rainfall.
- The road gets at most SUN_SHARE of the direct sun an open, level road would on an equinox day (`sunshine`). It's worked
  out hour by hour from the scene's own trees and the ground around, so a road along a south-facing slope, in a gully or
  under a closed canopy is dark, and a wide clearing or a north-facing cutting isn't.

**Grip.** Sources, against a dry road:

- Michelin's "The Tyre: Grip" gives a damp road (a film under 10 microns) 0.8 of the dry road's grip at 60 km/h and 0.7
  at 100 km/h, and 0.6 and 0.4 under 1.5 mm of water.
- On unsealed roads Paige-Green measured 5.9 m/s2 of braking dry (45 sections) and 5.3 wet (6 sections), so 0.90 (quoted
  in "Skid Resistance of Magnesium Chloride Roads").

The seal's 0.82 is 0.84 of the open road's 0.98, a little over Michelin's figures: a shaded road is damp in patches, and
its wheel paths dry first. That step is our estimate. Gravel and dirt take the 0.90. AC has one grip per surface, so the
change is made in steps over 48 m (`textures.DAMP_M`), each its own KEY (`STEPS`), none over 0.06.

**The AI** gets a slower pace over it (`slower`): corner speed goes with the square root of grip.

**Damp and dry layouts.** How damp the road is on the day depends on the weather, but Assetto Corsa has one fixed grip per
surface, and a track can only change it while driving through Custom Shaders Patch's extended physics, which stops the
original game loading the track and voids laps. So a track with damp road has each layout twice, damp (the default) and
dry (`layout_key`), each with its own road, grip and AI pace, and the player picks.

**Look.** The road's own texture, darkened in patches, with moss along its edges and leaf litter (`textures.damp_road`),
and a little more sheen. The changes at a stretch's two ends share a texture of their own, along which the patches grow
and then shrink again: it's dry at both its edges, so none of its damp half blends into the dry road as it repeats.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence

import numpy as np
from scipy.spatial import cKDTree

from mapcreator.core import textures
from mapcreator.core.mesh import SHADED_PREFIX
from mapcreator.core.scene import LocalFrame, Material, Mesh

NOTE = ("Damp road is modelled: no data source maps it, so where the road is damp, and how much grip it loses, are",
        "estimates from the vegetation data above, the trees and the shape of the ground.")

DAMP, DRY_ROAD = "damp", "dry"  # the two conditions, as the layouts' names say them
ABOUT = {"": "", DAMP: " The road is damp and slippery in the shade of wet forest, as on a cool day.",
         DRY_ROAD: " The road is dry throughout, as on a hot day."}

STEP_M = 5.0  # stations looked at
WET_REACH_M, WET_SHARE = 40.0, 0.5
SUN_SHARE = 0.5  # estimate: 0.45 to 0.55 find almost the same road on Tasmania's west coast
TREE_REACH_M = 80.0  # trees further off shade the road only when the sun is low
CROWN_PER_M, CROWN_M = 0.15, (1.5, 6.0)  # a crown's radius by its tree's height, and its bounds (estimate)
THROUGH = 0.4  # the share of the sun each crown in the way lets past (estimate)
HORIZON_M = (15.0, 30.0, 60.0, 120.0, 240.0, 480.0)
HOURS = np.arange(-5.5, 6.0, 1.0)  # from noon
SMOOTH_M = 60.0
MIN_GAP_M = 150.0  # a shorter dry gap between two damp stretches is damp too
MIN_RUN_M = 200.0  # a shorter damp stretch is left out: it would be mostly its own ends
# The change at each end runs this far either side of it, so all of it is one texture (`textures.damp_road`, DAMP_M long).
# Each end stands on an odd number of these (`_end`). So every change starts and stops on a whole number of DAMP_M, where
# the damp texture and every road texture start again: the damp patches would break off in a line anywhere else.
SNAP_M = textures.DAMP_M / 2
SLOW_BEFORE_M = 20.0  # the AI slows this far ahead of the change

# Each surface's steps, from dry to damp: (KEY, friction). No KEY contains another, nor any other surface's.
STEPS = {"ROAD": (("DAMPA", 0.93), ("DAMPB", 0.875), ("DAMPC", 0.82)),
         "GRAVEL": (("MOISTA", 0.76), ("MOISTB", 0.72)),
         "DIRT": (("MUDDYA", 0.685), ("MUDDYB", 0.65))}
DRY = {"ROAD": 0.98, "GRAVEL": 0.80, "DIRT": 0.72}  # `package`'s own
KEYS = tuple(k for steps in STEPS.values() for k, _ in steps)

SUFFIX = {"full": "_damp", "ends": "_damp_ends"}
# KN5 values against the dry material's: a damp seal shines a little, damp earth hardly.
_SHEEN = {"road": {"ksSpecular": 0.14, "ksSpecularEXP": 45.0}, "gravel": {"ksSpecular": 0.05, "ksSpecularEXP": 22.0},
          "dirt": {"ksSpecular": 0.04, "ksSpecularEXP": 22.0}}
_BASE = {"road": "road_marked", "road_plain": "road_plain", "gravel": "gravel_road",
         "gravel_narrow": "gravel_road_narrow", "dirt": "dirt_road", "dirt_narrow": "dirt_road_narrow"}
_KEY_OF = {"1ROAD_": "ROAD", "1GRAVEL_": "GRAVEL", "1DIRT_": "DIRT"}


def layout_key(key: str, condition: str) -> str:
    """The folder id of a layout (`layout.Layout.key`) in a condition: the damp one keeps the layout's own, if any."""
    if condition == DRY_ROAD:
        return f"{key}_{DRY_ROAD}" if key else DRY_ROAD
    return key or condition


def by_layout(found: dict, label: str):
    """`found` has a value for each direction, by layout label ("main" for a track with one): the one for `label`, which
    may be that direction's damp or dry layout. None if there's none."""
    if label in found:
        return found[label]
    return found.get("main" if label in (DAMP, DRY_ROAD) else label.removesuffix(f"_{DRY_ROAD}"))


# -- which forests --------------------------------------------------------------------------------------------------

_TASVEG_OTHER = frozenset("NAF NAR SRF".split())  # blackwood forest, and scrub that is young rainforest


def wet_tasveg(code: str) -> bool:
    """Wet eucalypt forest (W..), rainforest (R..), and the few others as wet."""
    return code[:1] in ("W", "R") or code in _TASVEG_OTHER


# Rainforest (1 cool temperate, 2 tropical and subtropical, 6 warm temperate) and tall wet eucalypt forest; not 62, dry
# rainforest and vine thicket.
NVIS = frozenset({1, 2, 3, 6, 54, 60})


def wet_svtm(pct) -> bool:
    if pct.formation == "Rainforests":
        return not pct.veg_class.startswith(("Dry", "Western"))
    return pct.formation == "Wet Sclerophyll Forests (Shrubby sub-formation)"


def wet_evc(name: str) -> bool:
    """By an EVC's name; a mosaic goes by its first, as its tree ferns do."""
    first = name.strip().removeprefix("Mosaic of ").split("/")[0].strip()
    return ("Rainforest" in first and "Dry" not in first) or first in (
        "Wet Forest", "Damp Forest", "Shrubby Wet Forest", "Montane Wet Forest")


_QLD_WET = frozenset({"2", "4", "6"})  # wet vine forests; 3, 5 and 7 include the drier ones and thickets


def wet_qld_re(r) -> bool:
    bvg = r.bvg.strip()
    return r.re1[:1].isdigit() and ("".join(ch for ch in bvg if ch.isdigit()) in _QLD_WET or bvg == "8a")


# -- where ----------------------------------------------------------------------------------------------------------

def sun_path(lat: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The sun through an equinox day at latitude `lat`: unit vectors (east, north) across the ground, the tangent of
    its height, and each hour's share of the day's sun on level ground."""
    h, phi = np.radians(HOURS * 15.0), math.radians(lat)
    up, north, east = math.cos(phi) * np.cos(h), -math.sin(phi) * np.cos(h), -np.sin(h)
    flat = np.maximum(np.hypot(east, north), 1e-9)
    return np.column_stack([east, north]) / flat[:, None], up / flat, up / up.sum()


def sunshine(xy: np.ndarray, z: np.ndarray, trees_xy: np.ndarray, tops: np.ndarray, heights: np.ndarray,
             ground: Callable, lat: float) -> np.ndarray:
    """The share of an equinox day's direct sun that reaches each point: `tops` are the trees' tops (metres above the
    datum, as `z` is) and `ground(e, n)` the ground's height."""
    toward, tan, share = sun_path(lat)
    xy, z = np.asarray(xy, float), np.asarray(z, float)
    far = np.asarray(HORIZON_M)
    at = xy[:, None, None] + toward[None, :, None] * far[None, None, :, None]
    land = np.asarray(ground(at[..., 0].ravel(), at[..., 1].ravel()), float).reshape(at.shape[:3])
    slope = np.where(np.isfinite(land), (land - z[:, None, None]) / far, -np.inf).max(axis=2)
    lit = (slope < tan).astype(float)
    if len(trees_xy):
        radius = np.clip(CROWN_PER_M * heights, *CROWN_M)
        near = cKDTree(trees_xy).query_ball_point(xy, TREE_REACH_M)
        for i, own in enumerate(near):
            if not own:
                continue
            d = trees_xy[own] - xy[i]
            along = d @ toward.T  # (trees, hours)
            off = np.abs(d[:, :1] * toward[:, 1] - d[:, 1:] * toward[:, 0])
            crowns = (along > 0) & (off < radius[own, None]) & (z[i] + along * tan < tops[own, None])
            lit[i] *= THROUGH ** crowns.sum(axis=0)
    return lit @ share


def _runs(on: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate([[0], np.asarray(on, np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), (np.flatnonzero(d == -1) - 1).tolist()))


def snap_m(length: float, closed: bool = False) -> float:
    """What the stretches' ends stand on odd numbers of: SNAP_M, or on a lap what it's stretched to there, as the road's
    texture is (`mesh.ribbon_meshes`)."""
    return 2 * length / max(round(length / textures.ROAD_TILE_M), 1) if closed else SNAP_M


def _end(at: float, snap: float) -> float:
    """The nearest place to `at` metres for a stretch's end: an odd number of `snap`."""
    return (2 * round((at / snap - 1) / 2) + 1) * snap


def tidy(s: np.ndarray, on: np.ndarray, length: float, snap: float = SNAP_M) -> list[tuple[float, float]]:
    """Damp stretches as (from, to) metres: gaps under MIN_GAP_M closed, stretches under MIN_RUN_M left out, and each
    end that isn't the road's own where `_end` puts it."""
    runs: list[list[float]] = []
    for a, b in _runs(on):
        a, b = (0.0 if a == 0 else float(s[a])), (length if b == len(s) - 1 else float(s[b]))
        if runs and a - runs[-1][1] < MIN_GAP_M:
            runs[-1][1] = b
        else:
            runs.append([a, b])
    out = []
    for a, b in runs:
        a = 0.0 if a < 2 * snap else _end(a, snap)
        b = length if b > length - 2 * snap else _end(b, snap)
        if b - a >= min(MIN_RUN_M, length):
            out.append((a, b))
    return out


def plan(s: np.ndarray, xy: np.ndarray, z: np.ndarray, wet: Callable, trees_xy: np.ndarray, tops: np.ndarray,
         heights: np.ndarray, ground: Callable, lat: float, *, closed: bool = False,
         roofed: np.ndarray | None = None) -> dict:
    """The damp stretches of a road (centreline `s`, `xy`, `z`), and what they were found from, for `damp.json`.
    `wet(xy)`: whether each point is in wet forest. `roofed`: per station, under a tunnel's roof, never damp."""
    length = float(s[-1])
    at = np.unique(np.append(np.arange(0.0, length, STEP_M), length))
    p = np.column_stack([np.interp(at, s, xy[:, k]) for k in (0, 1)])
    a = np.arange(8) * np.pi / 4
    ring = np.vstack([[0.0, 0.0], *(r * np.column_stack([np.cos(a), np.sin(a)]) for r in (WET_REACH_M / 2, WET_REACH_M))])
    share = np.asarray(wet((p[:, None] + ring[None]).reshape(-1, 2)), float).reshape(len(p), -1).mean(axis=1)
    forest = share >= WET_SHARE
    sun = np.ones(len(p))
    if forest.any():
        sun[forest] = sunshine(p[forest], np.interp(at[forest], s, z), trees_xy, tops, heights, ground, lat)
    n = max(int(round(SMOOTH_M / STEP_M / 2)), 1)
    pad = np.pad(sun, n, mode="edge")
    smooth = np.convolve(pad, np.full(2 * n + 1, 1 / (2 * n + 1)), mode="valid")
    dark = forest & (smooth <= SUN_SHARE)
    if roofed is not None:
        dark &= ~(np.interp(at, s, np.asarray(roofed, float)) > 0)
    snap = snap_m(length, closed)
    runs = tidy(at, dark, length, snap)
    if closed and runs:
        # A lap damp where it joins stays so only if both sides are and the damp texture comes out whole there. Otherwise
        # it's dry there, so that neither the grip nor the look changes suddenly.
        starts, ends = runs[0][0] == 0.0, runs[-1][1] == length
        whole = abs(length / (2 * snap) - round(length / (2 * snap))) < 1e-6
        if starts and not (ends and whole):
            runs[0] = (snap, runs[0][1])
        if ends and not (starts and whole):
            runs[-1] = (runs[-1][0], (2 * math.floor(length / snap / 2 - 1 + 1e-9) + 1) * snap)
        runs = [r for r in runs if r[1] - r[0] >= MIN_RUN_M]
    return {"runs": [[round(a, 3), round(b, 3)] for a, b in runs], "snap_m": snap, "length_m": round(length, 1),
            "damp_m": round(sum(b - a for a, b in runs), 1), "wet_forest_m": round(float(forest.mean()) * length, 1),
            "sun_in_forest": round(float(sun[forest].mean()), 3) if forest.any() else None}


def level(d: np.ndarray, runs: Sequence, length: float, ramp: float = 2 * SNAP_M) -> np.ndarray:
    """How damp the road is at `d` metres along it: 0 dry, 1 damp, straight between over `ramp` metres centred on each end
    (none at the road's own ends)."""
    d = np.asarray(d, float)
    out = np.zeros(d.shape)
    for a, b in runs:
        up = np.ones(d.shape) if a <= 0 else np.clip((d - a) / ramp + 0.5, 0, 1)
        down = np.ones(d.shape) if b >= length - 0.05 else np.clip((b - d) / ramp + 0.5, 0, 1)
        out = np.maximum(out, np.minimum(up, down))
    return out


# -- the road -------------------------------------------------------------------------------------------------------

def _split(m: Mesh, name: str, material: str, own: np.ndarray, uvs: np.ndarray) -> Mesh:
    used, tri = np.unique(np.asarray(m.triangles)[own], return_inverse=True)
    return dataclasses.replace(m, name=name, material=material, positions=m.positions[used], normals=m.normals[used],
                               uvs=uvs[used].astype(np.float32), triangles=tri.reshape(-1, 3))


def split_road(meshes: Sequence[Mesh], doc: dict, s: np.ndarray, xy: np.ndarray, frame: LocalFrame
               ) -> tuple[list[Mesh], dict[str, Material]]:
    """`meshes` with the road on the damp stretches (`doc`, `plan`'s) as meshes of its own, by grip step and look, and
    the materials they need. Whole triangles change hands, so the road's shape doesn't change. The route's own road
    changes over a ramp at each end; a side road joining it is damp or dry by the route beside it. Roads over or under
    the route, kerbs, and the road under a tunnel's roof stay as they are."""
    runs, snap, length = doc["runs"], doc["snap_m"], float(s[-1])
    if not runs:
        return list(meshes), {}
    tree = cKDTree(xy)
    out: list[Mesh] = []
    looks: set[str] = set()
    for m in meshes:
        prefix = next((p for p in _KEY_OF if m.name.startswith(p)), None)
        tail = m.name[len(prefix):] if prefix else ""
        if prefix is None or not m.renderable or m.material not in _BASE or tail.startswith(("X", SHADED_PREFIX)):
            out.append(m)
            continue
        t, uvs = np.asarray(m.triangles), np.asarray(m.uvs, float)
        repeats = 2 if m.material.startswith(("gravel", "dirt")) else 4  # of the dry texture along one of the damp ones
        # The route's own ribbon: its texture runs along it with the stations, so v says where each triangle is.
        ribbon = tail.isdigit()
        if ribbon:
            d = uvs[t, 1].mean(axis=1) * 2 * snap / repeats
        else:
            e, n, _ = frame.from_ac(m.positions.astype(float)[t].mean(axis=1))
            d = s[tree.query(np.column_stack([e, n]))[1]]
        wet = level(d, runs, length, 2 * snap)
        if not ribbon:
            wet = np.where(wet >= 0.5, 1.0, 0.0)
        if not (wet > 0).any():
            out.append(m)
            continue
        steps = STEPS[_KEY_OF[prefix]]
        step = np.where(wet <= 0, 0, np.minimum((wet * len(steps)).astype(int) + 1, len(steps)))
        # Which texture: 0 the dry one, 1 the damp one, then one for each change the mesh has a part of.
        look, changes = np.where(wet <= 0, 0, 1), []
        for kind, ends in (("in", [a for a, _ in runs]), ("out", [b for _, b in runs])):
            for end in ends:
                part = (wet > 0) & (wet < 1) & (np.abs(d - end) < snap)
                if part.any():
                    changes.append((kind, end - snap))
                    look[part] = 1 + len(changes)
        names: dict[str, int] = {}
        for k, lk in sorted({*zip(step.tolist(), look.tolist())}):
            mine = (step == k) & (look == lk)
            if k == 0:
                out.append(_split(m, m.name, m.material, mine, uvs))
                continue
            kind, own = "full", uvs.copy()
            if lk == 1:
                own[:, 1] /= repeats
            else:  # its half of the texture, once along the change: "in" is the first, "out" the second
                way, start = changes[lk - 2]
                along = np.clip(own[:, 1] / repeats - start / (2 * snap), 0.0, 1.0)
                kind, own[:, 1] = "ends", (along + (way == "out")) / 2
            looks.add(m.material + SUFFIX[kind])
            key = f"1{steps[k - 1][0]}_{tail}"
            names[key] = names.get(key, 0) + 1
            out.append(_split(m, key + (f"_{names[key]}" if names[key] > 1 else ""), m.material + SUFFIX[kind], mine, own))
    return out, {name: material(name) for name in sorted(looks)}


def material(name: str) -> Material:
    """The material of a damp stretch, by its name: the dry road's and one of `SUFFIX`."""
    base, kind = next((name[:-len(x)], k) for k, x in SUFFIX.items() if name.endswith(x))
    group = base.split("_")[0]
    ground = {"ksAmbient": 0.35, "ksDiffuse": 0.42} if group == "road" else {"ksAmbient": 0.36, "ksDiffuse": 0.44}
    return Material(name, f"{_BASE[base]}{SUFFIX[kind]}", properties=ground | _SHEEN[group])


def materials(base: Sequence[str], present) -> list[str]:
    """The damp materials that stand in for any of the dry ones named, of those `present`."""
    return [b + x for b in base for x in SUFFIX.values() if b + x in present]


# -- the AI ---------------------------------------------------------------------------------------------------------

def pace(surface: str) -> float:
    """What the AI's corner speed on a damp surface (a KEY of `STEPS`) is, against the same surface dry."""
    return round(math.sqrt(STEPS[surface][-1][1] / DRY[surface]), 3)


def ai_runs(doc: dict, surface_at: Callable, length: float) -> list[tuple[float, float, float]]:
    """(from, to, pace) along the centreline: each damp stretch with its ends, and SLOW_BEFORE_M more either way, split
    where the surface changes. `surface_at(metres)`: the KEY of `STEPS` at each of an array of stations."""
    out = []
    for a, b in doc["runs"]:
        d = np.arange(max(a - doc["snap_m"] - SLOW_BEFORE_M, 0.0), min(b + doc["snap_m"] + SLOW_BEFORE_M, length), 1.0)
        keys = np.asarray(surface_at(d), object)
        cuts = [0, *(np.flatnonzero(keys[1:] != keys[:-1]) + 1).tolist(), len(d)]
        out += [(float(d[i]), float(d[j - 1]) + 1.0, pace(keys[i])) for i, j in zip(cuts, cuts[1:])]
    return out


def slower(hints: Sequence, damp: Sequence) -> list[tuple[float, float, float]]:
    """The AI's pace hints (start, end, pace) with the damp stretches' (start, end, pace) multiplied in, all as
    fractions of its line: on top of a bend's or the gravel's own hint, as those are worked out for a dry road."""
    cuts = sorted({x for a, b, _ in [*hints, *damp] for x in (a, b)})
    out: list[tuple[float, float, float]] = []
    for a, b in zip(cuts, cuts[1:]):
        own = [p for x, y, p in hints if x <= a and y >= b]
        wet = [p for x, y, p in damp if x <= a and y >= b]
        if not own and not wet:
            continue
        p = round(min(own, default=1.0) * min(wet, default=1.0), 4)
        if out and out[-1][1] == a and out[-1][2] == p:
            out[-1] = (out[-1][0], b, p)
        else:
            out.append((a, b, p))
    return out
