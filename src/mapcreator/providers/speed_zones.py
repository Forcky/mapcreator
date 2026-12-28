"""A government's speed zones, whichever state publishes them: the zones themselves (`Zone`, `SpeedZones`) and the
local mirror a worker reads them from (`write_mirror`, `read`). The providers fetch them (Tasmania's
`providers.tas_list.speed_limits`, Victoria's `providers.vic.speed_zones`, New South Wales'
`providers.nsw.speed_zones`, Western Australia's `providers.wa.speed_zones`, the ACT's `providers.act.assets`, which has a mirror of its own; New Zealand's `providers.nzta.speed_limits` gives areas, not lines, and has no mirror); `core.speed_zones` matches them to the route. A zone is a feature of its own: it sets the
speed signs and the curve markers' limit, never the road.

The mirror (`FORMAT_VERSION`): table `meta` (format version, the CRS its lines are in), table `sources` (name, url,
licence, fetched, modified, features), table `zones` (id, road number, carriageway, name, the limits each way, the
line as WKB) and an R*Tree `zones_rtree` on their boxes. `read` takes a box in the route's CRS and gives the zones in
it, reprojected where the mirror is in another CRS (the mainland states' span several MGA zones, so they're
kept in longitude and latitude). A refresh writes a new file and moves it into place, so no build reads a half-written one.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import shapely

FORMAT_VERSION = 1


@dataclass(frozen=True)
class Zone:
    """One speed zone: `forward` is its limit (km/h) for traffic travelling the way the line is drawn, `backward`
    against it; None where the zone gives none that way (one carriageway of a divided road, a ramp, or a zone
    published for one direction only)."""
    id: int
    road_no: str
    carriageway: str
    name: str
    forward: int | None
    backward: int | None
    line: shapely.LineString
    source: str = ""  # the state it came from, where a region has more than one (`regions`): ids are a source's own

    @property
    def one_way(self) -> bool:
        return self.forward is None or self.backward is None

    @property
    def label(self) -> str:
        """The zone's road as a build's report names it: its name and number where it has them."""
        if self.name and self.road_no:
            return f"{self.name} ({self.road_no})"
        return self.name or self.road_no or f"zone {self.id}"


@dataclass(frozen=True)
class Area:
    """A speed limit published as the area it holds in, whichever way a road there runs (New Zealand's)."""
    id: int
    name: str
    limit: int
    area: shapely.Geometry
    source: str = ""

    @property
    def label(self) -> str:
        return self.name or f"zone {self.id}"


@dataclass
class SpeedZones:
    """The zones in a box (or several), each once: lines, or a country's areas."""
    zones: list[Zone] | list[Area] = field(default_factory=list)

    def merged(self, other: "SpeedZones") -> "SpeedZones":
        seen = {(z.source, z.id) for z in self.zones}
        return SpeedZones(self.zones + [z for z in other.zones if (z.source, z.id) not in seen])


def chains(paths: list) -> list[shapely.LineString]:
    """A feature's paths as lines. Victoria's layer cuts one zone's line into pieces at its vertices (up to 51), and NSW's
    file draws a whole area's streets as one feature: the pieces are joined end to end where two meet, and a feature
    whose pieces don't all join gives a line per chain."""
    lines = [shapely.LineString([p[:2] for p in path]) for path in paths if len(path) >= 2]
    lines = [ln for ln in lines if ln.length > 0]
    if len(lines) <= 1:
        return lines
    merged = shapely.line_merge(shapely.MultiLineString(lines))
    return list(getattr(merged, "geoms", [merged]))


def paired(zones: list[Zone], digits: int = 7) -> list[Zone]:
    """Join the zones drawn on the same line (either way along it) into one with a limit each way: the two directions
    of a road. Where two give the same direction a limit, the lower stands. A zone whose line no other shares stays
    one-way (`core.speed_zones` gives it both ways)."""
    groups: dict[tuple, list[Zone]] = {}
    order = []
    for z in zones:
        key = tuple(tuple(round(c, digits) for c in xy) for xy in z.line.coords)
        rev = key[::-1]
        if key not in groups and rev in groups:
            z = Zone(z.id, z.road_no, z.carriageway, z.name, z.backward, z.forward, z.line.reverse())
            key = rev
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(z)
    out = []
    for key in order:
        group = groups[key]
        if len(group) == 1:
            out.append(group[0])
            continue
        fwd = [z.forward for z in group if z.forward is not None]
        back = [z.backward for z in group if z.backward is not None]
        first = min(group, key=lambda z: z.id)
        name = next((z.name for z in group if z.name), "")
        out.append(Zone(first.id, "", "", name, min(fwd) if fwd else None, min(back) if back else None, first.line))
    return out


def write_mirror(path: str | Path, zones: list[Zone], meta: dict, *, epsg: int, source: str) -> None:
    """Write the mirror at `path` (a new file, moved into place when complete): `zones`, their lines in `epsg`, and
    `meta` (the source's url, licence, fetched and modified dates) under the name `source`."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    try:
        con.executescript("""
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE sources (name TEXT PRIMARY KEY, url TEXT, licence TEXT, fetched TEXT, modified TEXT,
                                  features INTEGER);
            CREATE TABLE zones (id INTEGER PRIMARY KEY, road_no TEXT, carriageway TEXT, name TEXT, forward INTEGER,
                                backward INTEGER, wkb BLOB);
            CREATE VIRTUAL TABLE zones_rtree USING rtree(id, minx, maxx, miny, maxy);
        """)
        con.execute("INSERT INTO meta VALUES ('format_version', ?)", (str(FORMAT_VERSION),))
        con.execute("INSERT INTO meta VALUES ('crs', ?)", (f"EPSG:{epsg}",))
        con.execute("INSERT INTO sources VALUES (?, ?, ?, ?, ?, ?)",
                    (source, meta.get("url"), meta.get("licence"), meta.get("fetched"), meta.get("modified"),
                     len(zones)))
        for z in zones:
            if z.line.is_empty or z.line.length <= 0:
                continue
            x0, y0, x1, y1 = z.line.bounds
            con.execute("INSERT INTO zones VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (z.id, z.road_no, z.carriageway, z.name, z.forward, z.backward, shapely.to_wkb(z.line)))
            con.execute("INSERT INTO zones_rtree VALUES (?, ?, ?, ?, ?)", (z.id, x0, x1, y0, y1))
        con.commit()
    finally:
        con.close()
    tmp.replace(path)


def read(path: str | Path, bbox: tuple[float, float, float, float], epsg: int) -> SpeedZones:
    """The mirror's zones whose boxes meet `bbox` (in `epsg`), their lines in `epsg`. The file is opened read-only
    and immutable."""
    uri = f"file:{Path(path).as_posix()}?mode=ro&immutable=1"
    con = sqlite3.connect(uri, uri=True)
    try:
        version = con.execute("SELECT value FROM meta WHERE key = 'format_version'").fetchone()
        if version is None or int(version[0]) != FORMAT_VERSION:
            raise ValueError(f"speed limits mirror {path}: format {version} isn't {FORMAT_VERSION}; build it again")
        crs = con.execute("SELECT value FROM meta WHERE key = 'crs'").fetchone()
        stored = int(str(crs[0]).split(":")[-1]) if crs else epsg
        box = bbox if stored == epsg else _bounds(bbox, epsg, stored)
        rows = con.execute(
            "SELECT z.id, z.road_no, z.carriageway, z.name, z.forward, z.backward, z.wkb FROM zones_rtree r "
            "JOIN zones z ON z.id = r.id WHERE r.maxx >= ? AND r.minx <= ? AND r.maxy >= ? AND r.miny <= ?",
            (box[0], box[2], box[1], box[3])).fetchall()
    finally:
        con.close()
    lines = [shapely.from_wkb(wkb) for *_, wkb in rows]
    if stored != epsg and lines:
        lines = list(reproject(lines, stored, epsg))
    return SpeedZones([Zone(i, road, cway, name, fwd, back, line)
                       for (i, road, cway, name, fwd, back, _), line in zip(rows, lines)])


def _bounds(bbox, src: int, dst: int) -> tuple[float, float, float, float]:
    from pyproj import Transformer

    return Transformer.from_crs(src, dst, always_xy=True).transform_bounds(*bbox, densify_pts=21)


def reproject(lines, src: int, dst: int):
    """`lines` (shapely geometries) from `src` to `dst`."""
    from pyproj import Transformer

    t = Transformer.from_crs(src, dst, always_xy=True)
    return shapely.transform(list(lines), lambda xy: _xy(t, xy))


def _xy(t, xy):
    import numpy as np

    x, y = t.transform(xy[:, 0], xy[:, 1])
    return np.column_stack([x, y])
