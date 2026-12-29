"""What stands along the fields beside Britain's country roads, as `regions/british_edges.py` has it, from OpenStreetMap.

    python scripts/make_field_edges.py great-britain.sqlite > src/mapcreator/regions/british_edges.py

`great-britain.sqlite` is Britain's map index (`python -m mapcreator.providers.osm.index build`). At places EVERY_M apart
on country roads, it looks from the road's middle to FAR_M on either side for the first hedge, wall or fence that's mapped.
Most have none mapped. Each square of SQUARE_M takes the shares of the three from the places near it, those from where
most is mapped counting for more: where few are, fences are the ones left out.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections.abc import Iterator

import numpy as np
import shapely
from pyproj import Transformer

EPSG = 27700
EVERY_M, NEAR_M, FAR_M = 250.0, 1.5, 14.0
SQUARE_M, CELL_M, SPREAD_M = 20_000.0, 4_000.0, 12_000.0
COLUMNS, ROWS = 34, 62  # of the National Grid, from its south-west corner
KINDS = ("hedge", "wall", "fence")
ROADS = {"primary", "secondary", "tertiary", "unclassified"}


def country_roads(db: sqlite3.Connection, share: int) -> Iterator[np.ndarray]:
    """One in `share` of the roads outside towns, lon/lat."""
    for tags, coords in db.execute("select tags_json, coords from ways where kind = 'road' and (id / 7) % ? = 0", (share,)):
        t = json.loads(tags)
        if (t.get("highway") in ROADS and t.get("lit") != "yes" and t.get("oneway") != "yes"
                and t.get("maxspeed", "").split(" ")[0] not in ("20", "30")
                and not (t.get("tunnel") or t.get("bridge")) and t.get("sidewalk", "no") in ("no", "none", "separate")):
            yield np.frombuffer(coords, "<f8").reshape(-1, 2)


def places(roads: Iterator[np.ndarray], to: Transformer) -> tuple[np.ndarray, np.ndarray]:
    """Points along the roads, and the road's direction at each."""
    at, along = [], []
    for road in roads:
        q = np.column_stack(to.transform(*road.T))
        d = np.hypot(*np.diff(q, axis=0).T)
        s = np.r_[0.0, np.cumsum(d)]
        u = np.arange(75.0, s[-1] - 60.0, EVERY_M)
        if not len(u):
            continue
        k = np.clip(np.searchsorted(s, u) - 1, 0, len(d) - 1)
        t = (q[k + 1] - q[k]) / np.maximum(d[k], 1e-6)[:, None]
        at.append(q[k] + t * (u - s[k])[:, None])
        along.append(t)
    return np.concatenate(at), np.concatenate(along)


def barriers(db: sqlite3.Connection, to: Transformer) -> tuple[np.ndarray, np.ndarray]:
    geoms, kinds = [], []
    for tags, geom in db.execute("select tags_json, geom from features where kind = 'barrier'"):
        kind = json.loads(tags).get("barrier")
        if kind in KINDS:
            geoms.append(geom)
            kinds.append(KINDS.index(kind))
    lines = shapely.from_wkb(np.array(geoms, dtype=object))
    return shapely.transform(lines, lambda a: np.column_stack(to.transform(*a.T))), np.array(kinds)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("index")
    p.add_argument("--share", type=int, default=2, help="look at one road in this many")
    args = p.parse_args()
    db = sqlite3.connect(f"file:{args.index}?mode=ro", uri=True)
    to = Transformer.from_crs(4326, EPSG, always_xy=True)
    at, along = places(country_roads(db, args.share), to)
    lines, kinds = barriers(db, to)
    tree = shapely.STRtree(lines)
    normal = np.column_stack([-along[:, 1], along[:, 0]])
    cell = np.floor(at / CELL_M).astype(int)
    unique, of = np.unique(cell, axis=0, return_inverse=True)
    counts = np.zeros((len(unique), 4))
    for side in (1.0, -1.0):
        rays = shapely.linestrings(np.stack([at + normal * NEAR_M * side, at + normal * FAR_M * side], axis=1))
        r, b = tree.query(rays, predicate="intersects")
        far = shapely.distance(shapely.points(at[r]), shapely.intersection(rays[r], lines[b]))
        first = np.full(len(at), 3)
        order = np.argsort(-far)
        first[r[order]] = kinds[b[order]]
        np.add.at(counts, (of.ravel(), first), 1)
    mapped = counts[:, :3].sum(axis=1)
    weight = mapped / np.maximum(counts.sum(axis=1), 1)
    middle = (unique + 0.5) * CELL_M
    print(f'''"""What stands along the fields beside Britain's country roads, for each square of 20 km of the National Grid.

Made by `scripts/make_field_edges.py` from OpenStreetMap's hedges, walls and fences, (c) OpenStreetMap contributors, ODbL.
Each row is 20 km further north than the one below it, and each pair of digits 20 km further east: how many tenths of the
field roadsides that have a hedge, a wall or a fence have a hedge, and how many a wall. ".." is the sea, or too few to say.
Counted at {len(at):,} places, both sides of the road: {int(mapped.sum()):,} have one mapped.
"""

SQUARE_M = {SQUARE_M:_.1f}
ROWS = (''')
    for row in range(ROWS - 1, -1, -1):
        cells = []
        for column in range(COLUMNS):
            d = np.hypot(*(middle - (np.array([column, row]) + 0.5) * SQUARE_M).T)
            w = np.exp(-0.5 * (d / SPREAD_M) ** 2) * weight
            total = (counts[:, :3] * w[:, None]).sum(axis=0)
            land = counts[d < SQUARE_M * 0.71].sum() >= 8
            cells.append("".join(str(min(int(round(9 * v)), 9)) for v in (total / total.sum())[:2])
                         if land and total.sum() > 0.5 else "..")
        print(f'    "{" ".join(cells)}",')
    print(")")


if __name__ == "__main__":
    main()
