"""Speed zones along the route for the roadside furniture: a government's own speed zones, projected onto the route's
stations where they cover its road, and OpenStreetMap's `maxspeed` everywhere else.

**A speed zone is its own feature.** The zones say only what the signs beside the road read. They never touch the
road: its centreline, tags and routing stay OSM's, and OSM's `maxspeed` still decides what is the road's own (the
town-road rule for kerbs, `core.kerbs`; a slip ramp's spacing, `core.ramps`). What the zones set is the speed signs
and the limit a bend's curve alignment markers are judged against (`core.furniture`), and only those.

**Matching** (`project`). Each station takes the zone line nearest it within MATCH_M whose bearing there is within
BEARING_DEG of the route's, either way along it, and that the station isn't past either end of: a road crossing the
route, or one meeting it at a junction, never matches. A zone that gives a limit each way (`forward` along the way
its line is drawn, `backward` against it) gives the route's forward traffic the one for the way it travels along the
line, and its reverse traffic the other. A zone giving only one (a carriageway of a divided road, or one direction of
a road published as a zone per direction, as Victoria's are) gives that one; the other direction takes the nearest
one-way zone that gives it (the road's other direction, drawn as a line of its own), or failing that the same one. Matched stretches shorter than
MIN_STRETCH_M are dropped (a few metres of a State road alongside a junction), and so is a run of one pair of limits
that short inside a matched stretch (a side street's zone caught at a junction, or two directions' zone ends a metre
apart): it takes its neighbours' limits, so no pair of signs stands back to back. Gaps up to GAP_M between two
matched stretches are closed, each half from its own side (a zone line broken at an intersection); between two with the same
limits, gaps up to GAP_SAME_M that keep within DRIFT_M of those zones' lines (where the zone's line, drawn more
coarsely, strays from OSM's in a run of tight bends, or a realignment moved the road: eight such on the Lyell Highway,
40-350 m). The zones' own positions
are good to about 50 m, so a sign may stand that far from the real one.

A zone can also be an area (New Zealand's), whose limit holds both ways: each station takes the smallest area it stands
in, since a road's own zone lies inside a district's. Then the same short stretches go and the same gaps close.

**Which wins** (`merge`): the zone's limit where a zone covers, OSM's `maxspeed` elsewhere, and neither (NaN, no
sign, and the furniture's default for its curve markers) where neither has one.

**How the two compare** (`compare`): every station where a zone covers and OSM is tagged either agrees with both
directions' limits, with one only (a buffer zone OSM tags one way), or with neither; disagreeing stretches are listed
with their stations, the zone's road and both values, except those shorter than BOUNDARY_M, which are where the two
sources put a zone's end in slightly different places and are only counted.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely

FORMAT_VERSION = 1
MATCH_M = 15.0  # how far a zone line may be from the centreline and still be its road
BEARING_DEG = 30.0  # and how far its bearing may be from the route's (either way along it)
MIN_STRETCH_M = 40.0  # a matched stretch shorter than this is dropped
GAP_M = 40.0  # a gap up to this between two matched stretches is closed
GAP_SAME_M = 500.0  # and up to this between two with the same limits, if the gap keeps within DRIFT_M of their lines
DRIFT_M = 40.0
BOUNDARY_M = 50.0  # a disagreeing stretch shorter than this is a zone's end placed differently, only counted
BOX_M = 2000.0  # the zones are read in boxes about this long along the route
TANGENT_M = 3.0  # the zone's bearing is taken over this either side of the nearest point
END_M = 0.5  # a station whose nearest point is this close to a line's end is past it


@dataclass
class Projected:
    """The zones along the route: `forward` the limit (km/h) for traffic going the way the stations run, `backward` for
    the other way, NaN where no zone covers; `zone` the index of the zone covering each station, -1 where none."""
    forward: np.ndarray
    backward: np.ndarray
    zone: np.ndarray

    @property
    def covered(self) -> np.ndarray:
        return self.zone >= 0


def boxes(xy: np.ndarray, pad: float = MATCH_M + 5.0, length: float = BOX_M) -> list[tuple]:
    """Boxes (min x, min y, max x, max y) round the centreline, about `length` along it each, padded by `pad`."""
    xy = np.asarray(xy, float)
    if len(xy) == 0:
        return []
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    out = []
    for a in np.arange(0.0, max(s[-1], 1e-9), length):
        sel = (s >= a - 1.0) & (s <= a + length + 1.0)
        pts = xy[sel] if sel.any() else xy[[int(np.searchsorted(s, a)) - 1]]
        x0, y0 = pts.min(axis=0) - pad
        x1, y1 = pts.max(axis=0) + pad
        out.append((float(x0), float(y0), float(x1), float(y1)))
    return out


def project(s, xy, heading, zones) -> Projected:
    """Each station's zone (`zones`: objects with `line`, a shapely LineString in the route's CRS, and `forward` and
    `backward`, km/h or None), as the module describes."""
    s = np.asarray(s, float)
    xy = np.asarray(xy, float)
    n = len(s)
    fwd, back, which = np.full(n, np.nan), np.full(n, np.nan), np.full(n, -1)
    if n and len(zones) and all(hasattr(z, "area") for z in zones):
        return _in_areas(s, xy, zones)
    zones = [z for z in zones if z.line is not None and not z.line.is_empty and (z.forward or z.backward)]
    if not n or not zones:
        return Projected(fwd, back, which)
    lines = [z.line for z in zones]
    tree = shapely.STRtree(lines)
    pts = shapely.points(xy)
    pi, zi = tree.query(pts, predicate="dwithin", distance=MATCH_M)
    if len(pi):
        geoms = np.asarray(lines, dtype=object)[zi]
        dist = shapely.distance(pts[pi], geoms)
        at = shapely.line_locate_point(geoms, pts[pi])
        ln = shapely.length(geoms)
        a = shapely.get_coordinates(shapely.line_interpolate_point(geoms, np.clip(at - TANGENT_M, 0, ln)))
        b = shapely.get_coordinates(shapely.line_interpolate_point(geoms, np.clip(at + TANGENT_M, 0, ln)))
        t = b - a
        norm = np.hypot(t[:, 0], t[:, 1])
        h = np.asarray(heading, float)[pi]
        cos = (t[:, 0] * np.cos(h) + t[:, 1] * np.sin(h)) / np.maximum(norm, 1e-9)
        # A station past either end of a line isn't on that zone, however close (the gaps where zones meet close).
        inside = (at > END_M) & (at < ln - END_M)
        ok = (np.abs(cos) >= np.cos(np.radians(BEARING_DEG))) & (norm > 0) & inside
        order = np.lexsort((dist, pi))  # by station, nearest first
        best: dict[int, list] = {}  # station: [nearest zone, its limit forward, backward; the other way's one-way zone]
        for k in order:
            if not ok[k]:
                continue
            z = zones[zi[k]]
            along = cos[k] > 0  # the route's forward traffic travels the way the zone's line is drawn
            f, r = (z.forward, z.backward) if along else (z.backward, z.forward)
            got = best.get(pi[k])
            if got is None:
                best[pi[k]] = [zi[k], f, r]
            elif z.forward is None or z.backward is None:
                # A one-way zone for the direction the nearest one-way zone left open: the road's other direction.
                if got[1] is None and f is not None:
                    got[1] = f
                elif got[2] is None and r is not None:
                    got[2] = r
        for i, (zk, f, r) in best.items():
            f = f if f is not None else r
            r = r if r is not None else f
            fwd[i], back[i], which[i] = float(f), float(r), zk
    _clean(s, xy, lines, fwd, back, which)
    return Projected(fwd, back, which)


def _in_areas(s, xy, zones) -> Projected:
    """Each station's zone where the zones are areas (objects with `area` and `limit`, km/h)."""
    shapes = [z.area for z in zones]
    size = shapely.area(shapes)
    which = np.full(len(s), -1)
    points, areas = shapely.STRtree(shapes).query(shapely.points(xy), predicate="intersects")
    order = np.lexsort((areas, -size[areas]))  # the smallest last, so that it stays
    which[points[order]] = areas[order]
    limit = np.append(np.array([z.limit for z in zones], float), np.nan)[which]  # -1, in none, is the NaN at the end
    fwd, back = limit, limit.copy()
    _clean(s, xy, shapes, fwd, back, which)
    return Projected(fwd, back, which)


def _clean(s, xy, lines, fwd, back, which) -> None:
    """Drop matched stretches shorter than MIN_STRETCH_M, then close gaps up to GAP_M between matched stretches (or up
    to GAP_SAME_M between two with the same limits, where the gap keeps within DRIFT_M of their lines), each half from
    its own side. In place."""
    for i0, i1 in _runs(which >= 0):
        if s[i1] - s[i0] < MIN_STRETCH_M:
            fwd[i0:i1 + 1], back[i0:i1 + 1], which[i0:i1 + 1] = np.nan, np.nan, -1
    for i0, i1 in _runs(which < 0):
        if i0 == 0 or i1 == len(s) - 1:
            continue
        a, b = i0 - 1, i1 + 1
        if s[b] - s[a] > GAP_M:
            if s[b] - s[a] > GAP_SAME_M or fwd[a] != fwd[b] or back[a] != back[b]:
                continue
            near = shapely.union(lines[which[a]], lines[which[b]])
            if shapely.distance(shapely.points(xy[i0:i1 + 1]), near).max() > DRIFT_M:
                continue
        mid = (s[i0 - 1] + s[i1 + 1]) / 2
        for i in range(i0, i1 + 1):
            j = i0 - 1 if s[i] <= mid else i1 + 1
            fwd[i], back[i], which[i] = fwd[j], back[j], which[j]
    _slivers(s, fwd, back, which)


def _slivers(s, fwd, back, which) -> None:
    """Inside a covered stretch, a run of one pair of limits shorter than MIN_STRETCH_M takes its neighbours' limits:
    their own where they agree (or it has only one), else each half its own side's. These are a side street's zone
    or a junction's caught for a few metres, or two directions' zone ends a metre or two apart, and would each stand
    a pair of signs back to back. Shortest first, until none is left. In place."""
    for c0, c1 in _runs(which >= 0):
        while True:
            key = np.stack([fwd[c0:c1 + 1], back[c0:c1 + 1]], axis=1)
            cuts = np.flatnonzero((key[1:] != key[:-1]).any(axis=1)) + 1
            if not len(cuts):
                break
            starts = np.concatenate([[0], cuts]) + c0
            ends = np.concatenate([cuts, [c1 - c0 + 1]]) + c0 - 1
            lengths = s[ends] - s[starts]
            k = int(np.argmin(lengths))
            if lengths[k] >= MIN_STRETCH_M:
                break
            i0, i1 = starts[k], ends[k]
            a = i0 - 1 if k > 0 else None
            b = i1 + 1 if k < len(starts) - 1 else None
            if a is None or b is None or (fwd[a] == fwd[b] and back[a] == back[b]):
                j = a if b is None else b
                fwd[i0:i1 + 1], back[i0:i1 + 1], which[i0:i1 + 1] = fwd[j], back[j], which[j]
                continue
            mid = (s[a] + s[b]) / 2
            for i in range(i0, i1 + 1):
                j = a if s[i] <= mid else b
                fwd[i], back[i], which[i] = fwd[j], back[j], which[j]


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(mask).astype(int), [0]])))
    return list(zip(edges[::2], edges[1::2] - 1))


def merge(osm: np.ndarray, zones: Projected) -> tuple[np.ndarray, np.ndarray]:
    """The limits the furniture uses, forward and backward: the zones' where they cover, OSM's elsewhere (NaN where
    neither has one)."""
    osm = np.asarray(osm, float)
    cov = zones.covered
    return np.where(cov, zones.forward, osm), np.where(cov, zones.backward, osm)


def compare(s, osm, zones: Projected, names: list[str] | None = None) -> dict:
    """How OSM's `maxspeed` (NaN where untagged) and the zones compare along the route, in metres of stations, as the
    module describes. `names` are the zones' road names (by index), for the disagreeing stretches."""
    s = np.asarray(s, float)
    osm = np.asarray(osm, float)
    n = len(s)
    step = np.diff(s, append=s[-1] + (s[-1] - s[-2] if n > 1 else 1.0)) if n else np.zeros(0)
    cov = zones.covered
    tagged = np.isfinite(osm)
    both = cov & tagged
    eq_f = both & (osm == zones.forward)
    eq_b = both & (osm == zones.backward)
    agree = eq_f & eq_b
    one_way = both & (eq_f ^ eq_b)
    disagree = both & ~eq_f & ~eq_b

    def m(mask):
        return round(float(step[mask].sum()), 1)

    stretches, boundary = [], 0.0
    key = np.stack([osm, zones.forward, zones.backward, zones.zone.astype(float)], axis=1)
    for i0, i1 in _runs(disagree):
        j = i0
        for k in range(i0, i1 + 2):
            if k > i1 or not np.array_equal(key[k], key[j]):
                length = float(step[j:k].sum())
                if length < BOUNDARY_M:
                    boundary += length
                else:
                    z = int(zones.zone[j])
                    stretches.append({"from_m": round(float(s[j]), 1), "to_m": round(float(s[k - 1] + step[k - 1]), 1),
                                      "length_m": round(length, 1), "osm_kmh": int(osm[j]),
                                      "state_kmh": _pair(zones.forward[j], zones.backward[j]),
                                      **({"road": names[z]} if names is not None and 0 <= z < len(names) else {})})
                j = k
    return {
        "version": FORMAT_VERSION,
        "route_m": m(np.ones(n, bool)),
        "covered_m": m(cov),
        "agree_m": m(agree),
        "one_direction_m": m(one_way),
        "disagree_m": m(disagree),
        "disagree_at_zone_ends_m": round(boundary, 1),
        "filled_m": m(cov & ~tagged),
        "osm_only_m": m(~cov & tagged),
        "neither_m": m(~cov & ~tagged),
        "disagree": stretches,
    }


def _pair(f: float, b: float):
    """A zone's limit as reported: one number where both ways agree, else [forward, backward]."""
    return int(f) if f == b else [int(f), int(b)]
