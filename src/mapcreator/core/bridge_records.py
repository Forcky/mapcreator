"""Bridge records matched to OSM's bridges: a road authority's record of a structure, and of the clearance under it,
kept beside the OSM tags as a separate feature (the maintainer, 8 Dec 2026: OSM's tags are never overwritten).

The records come from a provider (in Tasmania, `providers.tas_list.structures`) as plain dicts in the region's CRS:
- a **structure**: `xy`, a `line` (the road it carries, as far as it runs on it) or None, and what it says of itself
  (`asset_type`, `name`, `number`, `road`, `span_type`, `max_width_m`), with its `source`;
- a **clearance**: `xy` and `clearance_m` (the least of its lanes'), with `name`, `number`, `road` and its `source`.

**Matching** (`annotate`, run by the route stage on crossings.json's and crossing_lines.json's crossings):
- A **structure** is matched where its line passes within STRUCTURE_MATCH_M of the crossing point running along the
  road it should carry (within ALONG_DEG): the crossing way for a crossing over the route, the route for one under
  it. A structure with no line is matched by its point alone, within POINT_MATCH_M, and says so (`by` "point").
- A **clearance** is the room under the structure at its point. Where the crossing's structure was matched by its
  line and a clearance carries the same structure number, within NUMBERED_MATCH_M (a wide bridge's clearance may be
  recorded over another carriageway), the nearest such is the crossing's (`by` "number"). Else it's matched by place:
  to the crossing nearest it within CLEARANCE_MATCH_M (`by` "place"), so two crossings under one structure (a divided
  road's carriageways) can share it, and a crossing takes the nearest clearance. It is the route's clearance only
  where the crossing way is over the route (`relation` "over"): `core.crossings.signed_under` then takes it ahead of
  OSM's `maxheight`. Under the route's own bridge, it's the room for the road below, and is kept for the record only.
- Each crossing matched gets `bridge_record`: `clearance_record_m` and `clearance_match_m`, `span_type`,
  `max_width_m` and `structure_match_m` where they're known, the records' own names (`clearance`, `structure`) and
  `sources`.

**The route's own bridges** (`route_bridges`): each run of the route on an OSM bridge, with the structure whose line
runs along it within STRUCTURE_MATCH_M (or whose point is within POINT_MATCH_M of it), for the report: the route's
bridges over water and gullies are in no crossing.

**The report** (`report`): each crossing over the route with a clearance from either side, OSM's (`maxheight`, as
`signed_under` reads it without the record) against the record's, and whether they agree (within AGREE_M).

Nothing here changes a bridge's geometry except through `signed_under`. `span_type` and `max_width_m` are recorded,
not built from: Tasmania's `MAX_WIDTH` isn't a deck's width (`providers.tas_list.structures`), and a span type gives
no span length to space piers by.
"""

from __future__ import annotations

import math

import numpy as np
import shapely

from mapcreator.core.centreline import cumulative

FORMAT_VERSION = 1

CLEARANCE_MATCH_M = 30.0  # a clearance's point this close to a crossing is the structure over it
NUMBERED_MATCH_M = 80.0  # a clearance numbered as the crossing's structure, this close to the crossing
STRUCTURE_MATCH_M = 25.0  # a structure's line passing this close to a crossing, along the road it carries
POINT_MATCH_M = 30.0  # a structure without a line: its point this close
ALONG_DEG = 30.0  # a structure's line runs along a road when within this of its heading
HEADING_REACH_M = 15.0  # a heading is taken over this far either side of a point
AGREE_M = 0.05  # OSM's and the record's clearances agree within this


def _heading_at(line: np.ndarray, at: float) -> np.ndarray | None:
    """A polyline's unit direction at `at` metres along it, over HEADING_REACH_M either side."""
    line = np.asarray(line, float)
    if len(line) < 2:
        return None
    s = cumulative(line)
    a, b = max(at - HEADING_REACH_M, 0.0), min(at + HEADING_REACH_M, float(s[-1]))
    p = np.array([np.interp(a, s, line[:, 0]), np.interp(a, s, line[:, 1])])
    q = np.array([np.interp(b, s, line[:, 0]), np.interp(b, s, line[:, 1])])
    d = q - p
    n = float(np.hypot(*d))
    return d / n if n > 1e-9 else None


def _angle(u: np.ndarray | None, v: np.ndarray | None) -> float | None:
    if u is None or v is None:
        return None
    return math.degrees(math.acos(min(abs(float(u @ v)), 1.0)))


def _line_heading(line: shapely.LineString, near: shapely.Point) -> np.ndarray | None:
    return _heading_at(np.asarray(line.coords)[:, :2], float(line.project(near)))


def _structure_for(point: np.ndarray, heading: np.ndarray | None,
                   structures: list[dict]) -> tuple[dict, float, str] | None:
    """The structure carrying the road through `point` along `heading`: the nearest whose line passes within
    STRUCTURE_MATCH_M running along it; else, without a line, the nearest point within POINT_MATCH_M."""
    p = shapely.Point(point)
    by_line, by_point = [], []
    for st in structures:
        line = st.get("line")
        if line is not None:
            d = float(line.distance(p))
            if d <= STRUCTURE_MATCH_M:
                angle = _angle(_line_heading(line, p), heading)
                if angle is not None and angle <= ALONG_DEG:
                    by_line.append((d, st["id"], st))
        else:
            d = float(np.hypot(*(np.asarray(st["xy"], float) - point)))
            if d <= POINT_MATCH_M:
                by_point.append((d, st["id"], st))
    if by_line:
        d, _, st = min(by_line, key=lambda t: (t[0], t[1]))
        return st, d, "line"
    if by_point:
        d, _, st = min(by_point, key=lambda t: (t[0], t[1]))
        return st, d, "point"
    return None


def _named(rec: dict, keys: tuple[str, ...]) -> dict:
    return {k: rec[k] for k in keys if rec.get(k) is not None}


def _number(value) -> str | None:
    """A structure number as compared (`SG 5570`), or None for none (`Not provided`)."""
    text = " ".join(str(value or "").upper().split())
    return text if text and any(ch.isdigit() for ch in text) else None


def annotate(crossings: list[dict], records, route_xy: np.ndarray) -> int:
    """Add `bridge_record` to each crossing a record matches (see the module's notes); returns how many matched.
    `records` has `structures` and `clearances` (dicts with their `source`); `route_xy` is the route's polyline."""
    route_xy = np.asarray(route_xy, float)
    points = np.array([c["xy"] for c in crossings], float).reshape(-1, 2)
    nearest: dict[int, tuple[float, int, dict]] = {}
    for cl in records.clearances:
        if not len(points):
            break
        d = np.hypot(*(points - np.asarray(cl["xy"], float)).T)
        best = float(d.min())
        if best > CLEARANCE_MATCH_M:
            continue
        # Every crossing as near as the nearest (within a metre): the carriageways under one structure.
        for i in np.flatnonzero(d <= best + 1.0).tolist():
            if i not in nearest or (d[i], cl["id"]) < nearest[i][:2]:
                nearest[i] = (float(d[i]), cl["id"], cl)
    matched = 0
    for i, c in enumerate(crossings):
        rec: dict = {}
        sources = set()
        xy = np.asarray(c["xy"], float)
        if c.get("relation") == "over":
            heading = _heading_at(c["line"], c["line_at_m"])
        else:
            heading = _heading_at(route_xy, float(c["at_m"]))
        found = _structure_for(xy, heading, records.structures)
        numbered = None
        if found is not None:
            st, d, by = found
            rec |= {"span_type": st.get("span_type"), "max_width_m": st.get("max_width_m"),
                    "structure_match_m": round(d, 1), "structure": {
                        **_named(st, ("name", "number", "asset_type", "road")), "by": by}}
            sources.add(st["source"])
            number = _number(st.get("number")) if by == "line" else None
            same = [(float(np.hypot(*(np.asarray(cl["xy"], float) - xy))), cl["id"], cl)
                    for cl in records.clearances if number is not None and _number(cl.get("number")) == number]
            same = [t for t in same if t[0] <= NUMBERED_MATCH_M]
            numbered = min(same, key=lambda t: t[:2]) if same else None
        clear, clear_by = (numbered, "number") if numbered is not None else (nearest.get(i), "place")
        if clear is not None:
            d, _, cl = clear
            rec = {"clearance_record_m": cl["clearance_m"], "clearance_match_m": round(d, 1),
                   "clearance": {**_named(cl, ("name", "number", "road", "lanes_m")), "by": clear_by}, **rec}
            sources.add(cl["source"])
        if rec:
            c["bridge_record"] = {**rec, "sources": sorted(sources)}
            matched += 1
    return matched


def route_bridges(runs: list[dict], route_xy: np.ndarray, records) -> list[dict]:
    """Each run of the route on an OSM bridge (`runs`: `from_m`, `to_m`, `way_id`, `tags`), with the structure
    carrying it, where one does: for the report."""
    route_xy = np.asarray(route_xy, float)
    s = cumulative(route_xy)
    out = []
    for r in runs:
        tags = r.get("tags") or {}
        if str(tags.get("bridge") or "no").lower() in ("no", "", "low_water_crossing"):
            continue
        # Anywhere along the bridge: a long bridge's record may sit at one end of it.
        a, b = float(r["from_m"]), float(r["to_m"])
        inner = (s > a) & (s < b)
        ends = [np.array([np.interp(m, s, route_xy[:, 0]), np.interp(m, s, route_xy[:, 1])]) for m in (a, b)]
        span = shapely.LineString(np.vstack([ends[0][None], route_xy[inner], ends[1][None]]))
        if span.length <= 0:
            continue
        found = None
        for st in records.structures:
            line = st.get("line")
            if line is not None:
                d = float(line.distance(span))
                mid = line.interpolate(0.5, normalized=True)
                angle = _angle(_line_heading(line, mid), _heading_at(route_xy, a + float(span.project(mid))))
                ok = d <= STRUCTURE_MATCH_M and angle is not None and angle <= ALONG_DEG
            else:
                d = float(shapely.Point(st["xy"]).distance(span))
                ok = d <= POINT_MATCH_M
            if ok and (found is None or (d, st["id"]) < (found[1], found[0]["id"])):
                found = st, d, "line" if line is not None else "point"
        item = {"way_id": r["way_id"], "name": tags.get("name") or tags.get("bridge:name"),
                "from_m": round(float(r["from_m"]), 1), "to_m": round(float(r["to_m"]), 1)}
        if found is not None:
            st, d, by = found
            item |= {"structure": {**_named(st, ("name", "number", "asset_type", "road")), "by": by},
                     "span_type": st.get("span_type"), "max_width_m": st.get("max_width_m"),
                     "structure_match_m": round(d, 1), "sources": [st["source"]]}
        out.append(item)
    return out


def report(crossings: list[dict], file: str) -> list[dict]:
    """Each crossing over the route with a clearance from OSM or a record: both, and whether they agree."""
    from mapcreator.core.crossings import osm_signed_under

    out = []
    for c in crossings:
        if c.get("relation") != "over":
            continue
        osm, osm_on = osm_signed_under(c)
        record = (c.get("bridge_record") or {}).get("clearance_record_m")
        if osm is None and record is None:
            continue
        item = {"file": file, "crossing": c.get("id"), "at_m": c.get("at_m"), "way_id": c.get("way_id"),
                "name": c.get("name"), "osm_maxheight_m": osm, "osm_on": osm_on, "record_m": record}
        if record is not None:
            br = c["bridge_record"]
            item |= {"record": br.get("clearance", {}).get("name"), "match_m": br.get("clearance_match_m")}
        if osm is not None and record is not None:
            item["difference_m"] = round(record - osm, 2)
            item["verdict"] = "agree" if abs(record - osm) <= AGREE_M else "disagree"
        else:
            item["verdict"] = "record_only" if osm is None else "osm_only"
        out.append(item)
    return out
