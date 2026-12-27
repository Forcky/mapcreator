"""Trees and rows of trees where a map has them (`providers.osm.trees`): street trees, parks, windbreaks, avenues.

Only where no canopy model shows the real crowns, which is everywhere but Tasmania. There the other trees are made up:
ESA WorldCover says which 10 m cells have trees, which misses most rows a tree or two wide, and nobody knows where in a
cell each one stands.

**A row** (`planted`) has a tree about every ROW_SPACING_M: where both a row and its trees are mapped (174 rows across
Australia, Dec 2026) the middle case is 7.5 m, and four in five are 4 to 14.5 m. All of a row is one kind and about one
height, as a row is planted at one time. Its draws are its own, from its number in the map, so a row looks the same from
every track. A row whose trees are mapped one by one too is left out (`without_twins`).

**What kind:** the mapped genus or species (one tree in nine has either, hardly any row), else what's said of its leaves,
else a street tree in a town, or the kind that grows there (the vegetation map's).

**How many:** every one within NEAR_M of the road. Past that a city park's hundreds cost more frame rate than they show, so
FAR_SHARE of the single trees stand there, and every row, which shows from afar.

**Where** (`off_the_road`): at its own point. One closer to the road than trees may stand moves straight out, by MOVE_M at
the most (a line drawn from the air is a metre or two out), and past that it's left out.

A made-up tree within REPLACE_M of a mapped one is that tree (`replaced`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import shapely
from scipy.spatial import cKDTree

from mapcreator.core import species

ROW_SPACING_M = 7.5
ALONG_JITTER = 0.15  # of the spacing
ACROSS_JITTER_M = 0.3
ROW_HEIGHT_SPREAD = 0.08  # of the row's height, tree by tree
HEIGHT_M = (2.5, 45.0)
HEIGHT_GUESS_M = 18.0  # for a vegetation map that tells kinds apart by height, before it's known
MOVE_M = 2.5
MOVED_CLEAR_M = 0.05
REPLACE_M = 5.0
ON_ROW_M, TWIN_GAP_M = 3.0, 25.0
NEAR_M = 250.0  # as `scenery.NEAR_M`
FAR_SHARE = 0.3


@dataclass
class Mapped:
    """One tree (a point) or a row of them (a line)."""

    shape: shapely.Geometry
    family: str | None = None  # `core.species`' families, None where the map doesn't say
    height_m: float | None = None
    number: int = 0  # its number in the map, which its draws come from


@dataclass
class Trees:
    xy: np.ndarray
    height: np.ndarray
    family: np.ndarray  # object
    row: np.ndarray  # whether each stands in a row

    def __len__(self) -> int:
        return len(self.xy)

    def subset(self, keep) -> "Trees":
        return Trees(self.xy[keep], self.height[keep], self.family[keep], self.row[keep])


def row_points(line: shapely.LineString, rng: np.random.Generator) -> np.ndarray:
    """Where a row's trees stand: one at each end, the rest evenly between with a little jitter."""
    length = line.length
    gaps = max(int(round(length / ROW_SPACING_M)), 1)
    s = np.linspace(0.0, length, gaps + 1)
    if line.is_closed:
        s = s[:-1]
    s[1:-1] += rng.uniform(-1, 1, max(len(s) - 2, 0)) * ALONG_JITTER * length / gaps
    return shapely.get_coordinates(shapely.line_interpolate_point(line, s)) + rng.normal(0, ACROSS_JITTER_M, (len(s), 2))


def without_twins(found: list[Mapped]) -> list[Mapped]:
    """Without the rows whose trees are mapped one by one too: those with one within ON_ROW_M every TWIN_GAP_M."""
    single = shapely.STRtree([f.shape for f in found if f.shape.geom_type == "Point"])
    return [f for f in found if f.shape.geom_type == "Point"
            or len(single.query(f.shape, "dwithin", distance=ON_ROW_M)) < max(f.shape.length / TWIN_GAP_M, 2)]


def planted(found: list[Mapped], kind_at: Callable[[np.ndarray], np.ndarray], reach: shapely.Geometry,
            near: shapely.Geometry | None = None) -> Trees:
    """Each mapped tree and each of a row's, within `reach`, with its kind and height. `kind_at`: the family that grows at
    each point, for those the map says nothing of. `near`: where every single tree stands, not FAR_SHARE of them."""
    xy, height, family, row = [], [], [], []
    shapely.prepare(reach)
    found = [f for f in found if f.shape.geom_type in ("Point", "LineString") and reach.intersects(f.shape)]
    if near is not None:
        shapely.prepare(near)
        found = [f for f in found if f.shape.geom_type == "LineString" or near.intersects(f.shape)
                 or np.random.default_rng([f.number, 1]).random() < FAR_SHARE]
    found = without_twins(found)
    middles = np.array([f.shape.interpolate(0.5, normalized=True).coords[0] if f.shape.geom_type == "LineString"
                        else f.shape.coords[0] for f in found], float).reshape(-1, 2)
    grows = kind_at(middles) if len(found) else []
    for f, here in zip(found, grows):
        rng = np.random.default_rng(f.number)
        kind = f.family or here
        line = f.shape.geom_type == "LineString"
        points = row_points(f.shape, rng) if line else shapely.get_coordinates(f.shape)
        tall = f.height_m or float(species.made_up_heights(np.array([kind], object), rng)[0])
        spread = rng.normal(1, ROW_HEIGHT_SPREAD, len(points)) if line else np.ones(1)
        xy.append(points)
        height.append(np.clip(tall * spread, *HEIGHT_M))
        family += [kind] * len(points)
        row += [line] * len(points)
    out = Trees(np.vstack(xy) if xy else np.zeros((0, 2)), np.concatenate(height) if height else np.zeros(0),
                np.array(family, dtype=object), np.array(row, bool))
    return out.subset(shapely.contains_xy(reach, out.xy[:, 0], out.xy[:, 1])) if len(out) else out


def off_the_road(xy: np.ndarray, clear: shapely.Geometry) -> tuple[np.ndarray, np.ndarray]:
    """Each tree's place with those inside `clear` (where none may stand by the road) moved out to its edge, and which
    are left: not those further inside it than MOVE_M."""
    xy = np.asarray(xy, float).reshape(-1, 2).copy()
    keep = np.ones(len(xy), bool)
    shapely.prepare(clear)
    inside = np.flatnonzero(shapely.contains_xy(clear, xy[:, 0], xy[:, 1])) if len(xy) else []
    if len(inside):
        way = shapely.get_coordinates(shapely.shortest_line(shapely.points(xy[inside]), clear.boundary)).reshape(-1, 2, 2)
        step = way[:, 1] - way[:, 0]
        far = np.hypot(*step.T)
        keep[inside[far > MOVE_M]] = False
        xy[inside] += step * (1 + MOVED_CLEAR_M / np.maximum(far, 1e-6))[:, None]
    return xy, keep


def replaced(made_up: np.ndarray, mapped: np.ndarray) -> np.ndarray:
    """Which made-up trees stand where a mapped one does."""
    if not len(made_up) or not len(mapped):
        return np.zeros(len(made_up), bool)
    return cKDTree(mapped).query(made_up, distance_upper_bound=REPLACE_M)[0] < REPLACE_M
