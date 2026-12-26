"""The lists of features a build put together from share-alike data (OpenStreetMap's, under the ODbL) and from other
sources, written out so that they ship with the track.

A track is a Produced Work, but where one kind of feature comes from OpenStreetMap and another source both, the list
the track is made from is taken to be a Derivative Database: ODbL 4.4 puts it under the ODbL and 4.6 has it offered to
whoever gets the track (docs/data-sources.md, "ODbL obligations"). Each stage that makes such a list writes what it used
of it beside its other output (`write`), and the track stage puts them in one file (`gather`), `combined_data.geojson`.

A list all from one source isn't written: OpenStreetMap's own data is offered by how it was selected
(`providers.osm.roads.selection_note`), and another source's owes nothing to the ODbL.

Every feature names its sources. Their credits and licences are listed once, in the file's `sources`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import shapely

FILE = "combined_data.geojson"  # in the track
PREFIX = "combined_"  # a stage's own lists: combined_<kind>.geojson
LICENCE = "ODbL-1.0"
FORMAT_VERSION = 1


@dataclass
class Item:
    """One feature: its place in the region's CRS, the credits (`providers.base.Attribution`) of everything that gave its
    place or its properties, and what the build used of it."""

    geometry: shapely.Geometry
    credits: Sequence
    properties: dict = field(default_factory=dict)


def share_alike(credit) -> bool:
    return credit.licence.upper().startswith("ODBL")


def mixed(items: Iterable[Item]) -> bool:
    """Whether the list has both share-alike data and another source's in it."""
    kinds = {share_alike(c) for i in items for c in i.credits}
    return kinds == {True, False}


def name(credit) -> str:
    return f"{credit.dataset}: {credit.holder}"


def clear(stage: Path) -> None:
    """Take out the lists an earlier run of the stage left."""
    for old in Path(stage).glob(f"{PREFIX}*.geojson"):
        old.unlink()


def write(stage: Path, kind: str, items: Sequence[Item], to_lonlat, *, chosen: bool = False) -> bool:
    """Write the list of one `kind` of feature to the stage's directory, where it's a mixed one. `chosen`: write it
    whatever it holds, for a list all from one source that was picked by comparing the two."""
    items = [i for i in items if i.geometry is not None and not i.geometry.is_empty]
    if not items or not (chosen or mixed(items)):
        return False
    credits = {name(c): c for i in items for c in i.credits}

    def lonlat(xy: np.ndarray) -> np.ndarray:
        lon, lat = to_lonlat.transform(xy[:, 0], xy[:, 1])
        return np.round(np.column_stack([lon, lat]), 7)

    placed = shapely.transform(np.array([shapely.force_2d(i.geometry) for i in items], dtype=object), lonlat)
    features = [{"type": "Feature", "geometry": shapely.geometry.mapping(g),
                 "properties": {"feature": kind, **{k: v for k, v in i.properties.items() if v not in (None, "")},
                                "sources": sorted({name(c) for c in i.credits}), "license": LICENCE}}
                for g, i in zip(placed, items)]
    _write(Path(stage) / f"{PREFIX}{kind}.geojson", features,
           {n: {"licence": c.licence, "licence_url": c.licence_url, "credit": c.line()} for n, c in credits.items()})
    return True


def gather(stages: Iterable[Path], out: Path) -> list[str]:
    """Put the stages' lists in one file at `out`, and say which kinds it holds; none, and no file, without any."""
    features, sources, kinds = [], {}, []
    for stage in stages:
        for path in sorted(Path(stage).glob(f"{PREFIX}*.geojson")):
            doc = json.loads(path.read_text(encoding="utf-8"))
            features += doc["features"]
            sources |= doc["sources"]
            kinds.append(path.stem.removeprefix(PREFIX))
    if features:
        _write(Path(out), features, sources)
    else:
        Path(out).unlink(missing_ok=True)
    return sorted(kinds)


def _write(path: Path, features: list, sources: dict) -> None:
    path.write_text(json.dumps({"type": "FeatureCollection", "version": FORMAT_VERSION, "license": LICENCE,
                                "sources": dict(sorted(sources.items())), "features": features},
                               ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def along(xy: np.ndarray, s: np.ndarray, from_m: float, to_m: float, heading=None, offset=None):
    """The stretch of a centreline between two stations, `offset` metres to its left (an array by station; to the right
    where negative), or None where it's too short to draw."""
    xy, s = np.asarray(xy, float), np.asarray(s, float)
    if offset is not None:
        h = np.asarray(heading, float)
        xy = xy + np.asarray(offset, float)[:, None] * np.column_stack([-np.sin(h), np.cos(h)])
    on = np.flatnonzero((s > from_m) & (s < to_m))
    ends = [np.array([np.interp(m, s, xy[:, k]) for k in (0, 1)]) for m in (from_m, to_m)]
    pts = np.vstack([ends[0], xy[on], ends[1]])
    return shapely.LineString(pts) if np.hypot(*(pts[-1] - pts[0])) > 0.01 or len(on) > 1 else None


def runs(*arrays) -> list[tuple[int, int]]:
    """The stretches over which every array holds one value (NaN equal to NaN): [(first, last), ...]."""
    n = len(arrays[0])
    if not n:
        return []
    change = np.zeros(n - 1, bool)
    for a in arrays:
        a = np.asarray(a)
        same = a[1:] == a[:-1]
        if a.dtype.kind == "f":
            same |= np.isnan(a[1:]) & np.isnan(a[:-1])
        change |= ~same
    cuts = [0, *(np.flatnonzero(change) + 1).tolist(), n]
    return [(a, b - 1) for a, b in zip(cuts, cuts[1:])]
