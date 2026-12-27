"""Victoria's town trees, one by one with their heights: "Vicmap Vegetation - Tree Urban Point" (CC BY 4.0), from the
Victorian Government's open WFS by fixed tiles, cached.

**What it holds** (`open-data-platform:tree_urban`, 11,344,005 points, read 27 Dec 2026): metropolitan Melbourne with the
Dandenongs, and the towns of Ballarat, Shepparton, Wangaratta and Sale. "This dataset represents trees as points", found
by machine learning in high resolution aerial photography with no one's correction afterwards (the DataVic record), so a
few are other things. Each has a height and a crown radius in metres, and `dense_canopy`: Y where the crowns run together
(most of Sassafras, none of Brunswick). Heights date from 2017 to 2020 and photographs from 2018 to 2019, so newer estates'
trees are missing or still saplings. It names no species: a tree's kind comes from the vegetation map as before.

**Heights corrected.** A height is read at the tree's point, so a small tree under a tower has the tower's (124.5 m in
Melbourne's centre). Outside closed canopy nearly every tree is under SLENDER times its crown's radius (99% in eight sample
squares), so one that isn't is brought down to that, or to SMALL_M if that's more. Points under MIN_HEIGHT_M are left out.

**Where it's asked** (`SQUARES`): only in the 5 km squares of MGA zone 55 that hold any of its trees (counted from the
service, 27 Dec 2026), so a road elsewhere in Victoria asks nothing. The tiles are zone 55's wherever the road is.

Licence: the dataset's page on DataVic gives Creative Commons Attribution 4.0 International and "© Copyright State
Government of Victoria" (read 26 Dec 2026).
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import shapely

from mapcreator.config import Settings
from mapcreator.core.scenery import MappedTrees
from mapcreator.providers import cache, parcels
from mapcreator.providers.base import Attribution

ATTRIBUTION = Attribution(
    dataset='"Vicmap Vegetation - Tree Urban Point"',
    holder="© Copyright State Government of Victoria",
    licence="CC BY 4.0",
    licence_url="https://creativecommons.org/licenses/by/4.0/",
    note="A few heights beside tall buildings are reduced.",
)
URL = "https://opendata.maps.vic.gov.au/geoserver/wfs"
LAYER = "open-data-platform:tree_urban"
EPSG = 28355
PAGE = 5000
TILE_M = 1000
FETCH_WORKERS = 4
MIN_HEIGHT_M = 3.0  # lower ones are shrubs and new plantings
SLENDER = 8.0
SMALL_M = 12.0
SQUARE_M = 5000
# Northing // SQUARE_M: the runs of easting // SQUARE_M, first to last, that hold trees.
SQUARES = {
    1196: ((71, 72), (86, 89),), 1195: ((69, 73), (86, 89),), 1194: ((69, 73), (86, 89),), 1193: ((69, 73),),
    1192: ((69, 73),), 1172: ((63, 65),), 1171: ((62, 68),), 1170: ((42, 43), (62, 69),), 1169: ((42, 45), (59, 69),),
    1168: ((42, 45), (58, 68),), 1167: ((41, 46), (57, 69),), 1166: ((42, 46), (53, 69),), 1165: ((53, 72),),
    1164: ((53, 72),), 1163: ((53, 72),), 1162: ((54, 72),), 1161: ((54, 72),), 1160: ((54, 61), (64, 72),),
    1159: ((54, 61), (64, 72),), 1158: ((54, 59), (65, 75),), 1157: ((54, 57), (66, 75), (100, 101),),
    1156: ((55, 56), (66, 75), (100, 101),), 1155: ((66, 75), (100, 101),), 1154: ((66, 72),), 1153: ((65, 72),),
    1152: ((64, 69),), 1151: ((58, 60), (64, 68),), 1150: ((59, 68),), 1149: ((60, 69),), 1148: ((62, 66),),
    1147: ((62, 65),),
}


def _covered(i: int, j: int) -> bool:
    """Whether the tile (easting // TILE_M, northing // TILE_M) is in a square that holds trees."""
    n = SQUARE_M // TILE_M
    return any(a <= i // n <= b for a, b in SQUARES.get(j // n, ()))


def tiles(centre_xy, reach_m: float, epsg: int) -> list[tuple[int, int]]:
    """The tiles to ask for: those within `reach_m` of the centreline (in `epsg`) that may hold trees."""
    corridor = shapely.LineString(centre_xy).buffer(reach_m, quad_segs=4)
    if epsg != EPSG:
        corridor = shapely.transform(corridor, _to(epsg, EPSG))
    x0, y0, x1, y1 = (math.floor(v / TILE_M) for v in corridor.bounds)
    shapely.prepare(corridor)
    return [(i, j) for i in range(x0, x1 + 1) for j in range(y0, y1 + 1) if _covered(i, j)
            and corridor.intersects(shapely.box(i * TILE_M, j * TILE_M, (i + 1) * TILE_M, (j + 1) * TILE_M))]


def trees(centre_xy, reach_m: float, epsg: int, settings: Settings) -> MappedTrees | None:
    """The trees in the tiles within `reach_m` of the centreline, their points in `epsg`; None where there are none to
    ask for."""
    wanted = tiles(centre_xy, reach_m, epsg)
    if not wanted:
        return None
    with ThreadPoolExecutor(max_workers=FETCH_WORKERS) as pool:
        try:
            rows = np.vstack(list(pool.map(lambda key: _tile(key, settings), wanted)))
        except Exception:
            pool.shutdown(wait=False, cancel_futures=True)  # a service that's down isn't asked for the rest
            raise
    xy = rows[:, :2] if epsg == EPSG else _to(EPSG, epsg)(rows[:, :2])
    return tree_heights(xy, rows[:, 2], rows[:, 3], rows[:, 4] > 0)


def tree_heights(xy: np.ndarray, height: np.ndarray, radius: np.ndarray, closed: np.ndarray) -> MappedTrees:
    """The points as trees: heights that aren't the tree's own brought down, and the lowest left out (module notes)."""
    height = np.where(closed, height, np.minimum(height, np.maximum(SLENDER * radius, SMALL_M)))
    return MappedTrees(xy, height, closed).subset(height >= MIN_HEIGHT_M)


def _tile(key: tuple[int, int], settings: Settings) -> np.ndarray:
    """A tile's points: x, y (EPSG), height, crown radius, 1 in closed canopy."""
    path = settings.cache_dir / "vic_town_trees" / f"{key[0]}_{key[1]}.npy"
    try:
        return np.load(path)
    except (OSError, ValueError, EOFError):
        pass
    x, y = key[0] * TILE_M, key[1] * TILE_M
    got = parcels.wfs_features(URL, LAYER, (x, y, x + TILE_M, y + TILE_M), EPSG,
                               "ufi,height_m,canopy_radius_m,dense_canopy,geom", settings, cache=None, page=PAGE,
                               sort_by="ufi")
    rows = rows_from(got)
    # A point on two tiles' shared edge is the upper one's.
    rows = rows[(rows[:, 0] >= x) & (rows[:, 0] < x + TILE_M) & (rows[:, 1] >= y) & (rows[:, 1] < y + TILE_M)]
    cache.save_npy(path, rows)
    return rows


def rows_from(features: list[dict]) -> np.ndarray:
    """The service's features as `_tile`'s rows; one without a point or a height is left out."""
    out = []
    for f in features:
        p, g = f.get("properties") or {}, f.get("geometry") or {}
        if p.get("height_m") is None or not g.get("coordinates"):
            continue
        x, y = np.ravel(np.asarray(g["coordinates"], float))[:2]
        out.append((x, y, float(p["height_m"]), float(p.get("canopy_radius_m") or 0.0),
                    float(p.get("dense_canopy") == "Y")))
    return np.array(out, float).reshape(-1, 5)


def _to(src: int, dst: int):
    from pyproj import Transformer

    to = Transformer.from_crs(src, dst, always_xy=True)
    return lambda p: np.column_stack(to.transform(p[:, 0], p[:, 1]))
