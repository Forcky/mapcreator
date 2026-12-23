"""Turn a routed polyline into a smooth centreline sampled every metre.

OSM ways are straight lines between nodes (median 13 m apart on C324, but up
to 400 m on straights), so a raw polyline has a kink at every node and the
car feels each one. We fit a quintic smoothing spline in arc length whose
residual is bounded by `sigma_m` per point. That makes curvature continuous,
so bends ramp in and out like a designed road instead of arriving at a node.
We then evaluate it at true 1 m arc-length steps.

Tested on C324 (Nov 2026):
- A Savitzky-Golay filter left curvature spiking at every node, even with a
  50 m window.
- The spline at sigma 0.3 m stays within 1.3 m of OSM, inside OSM's own
  accuracy, and cuts the rate of curvature change roughly tenfold.

Turns at junctions come first. OSM draws a turn from one street into another
as a single corner node, and a spline held within a metre of it turns on the
spot (1.7 m radius at Richmond's Bridge Street into Wellington Street, Nov
2026). `fillet` rounds every such corner to `CORNER_RADIUS_M`, about the path
a car takes through a town junction, before the spline. A turn of more than
`REVERSAL_DEG` is the route going back the way it came, which no radius makes
drivable: the route stage refuses a route that drives road twice (`retraced`),
and validation reports any reversal left.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import splev, splprep
from scipy.optimize import least_squares

CORNER_RADIUS_M = 8.0
END_SHARE = 0.9  # of the road between a corner and the route's end, what its arc may use
CORNER_MIN_DEG = 45.0  # a single node turning this much is a corner, not a node along a curve
REVERSAL_DEG = 150.0
# Corners closer together than this that add up to a reversal are one U-turn (route_stage.u_turn). They share the
# road between them, so `fillet` can't round them, and turning 150 degrees in 12 m is a bend of 4.6 m radius on
# average, tighter than any real hairpin (validate.MIN_RADIUS_M).
REVERSAL_SPAN_M = 12.0
# With the roads' names to tell a U-turn from a hairpin, the span may be wider: across a divided road's median and
# back down the other carriageway is 12-15 m between the two corners (Dec 2026: 12.4 m in Bunbury, 14.6 m in Darwin).
NAMED_REVERSAL_SPAN_M = 15.0
ARC_STEP_M = 1.0

# Easing (`ease_tight`): a stretch tighter than EASE_RADIUS_M, a little over what validation refuses
# (validate.MIN_RADIUS_M), is redrawn with room for EASE_REACH_M either side, moving no more than EASE_SHIFT_M.
EASE_RADIUS_M = 6.0
EASE_LESS_M = (5.6, 5.25)  # what a stretch is widened to where EASE_RADIUS_M would move it too far
EASE_REACH_M = 25.0
EASE_SHIFT_M = 2.0  # about how far a road drawn from imagery can be out
# How closely the final spline follows the eased line. Its allowance is the whole route's too, and it goes where the
# line bends most: at 0.02 a long route's eased bends came back as tight as 4.4 m.
EASE_SIGMA_M = 0.003
EASE_LEAD_M = 6  # straight run added past each end for that spline, which bends most freely at its ends


@dataclass
class Centreline:
    s: np.ndarray  # (n,) distance along, metres
    xy: np.ndarray  # (n, 2)
    heading: np.ndarray  # (n,) radians, east = 0, counter-clockwise
    curvature: np.ndarray  # (n,) 1/m, positive = turning left
    source_index: np.ndarray  # (n,) index of the input segment each sample came from
    max_deviation_m: float  # largest distance from the input polyline (rounded junction corners included)


def cumulative(xy: np.ndarray) -> np.ndarray:
    d = np.hypot(*np.diff(xy, axis=0).T)
    return np.concatenate([[0.0], np.cumsum(d)])


def resample(xy: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points every `step` metres along a polyline, their distances, and their source segment."""
    keep = np.concatenate([[True], np.hypot(*np.diff(xy, axis=0).T) > 1e-6])
    xy = xy[keep]
    seg_ids = np.flatnonzero(keep)[:-1] if keep.sum() > 1 else np.zeros(0, dtype=int)
    s = cumulative(xy)
    n = max(int(np.floor(s[-1] / step)), 1)
    ss = np.linspace(0.0, s[-1], n + 1)
    out = np.column_stack([np.interp(ss, s, xy[:, 0]), np.interp(ss, s, xy[:, 1])])
    seg = np.clip(np.searchsorted(s, ss, side="right") - 1, 0, len(xy) - 2)
    return out, ss, seg_ids[seg] if len(seg_ids) else seg


def retraced(xy: np.ndarray, *, decimals: int = 2) -> tuple[float, int | None]:
    """Road the line drives more than once: its length, and the index of the point where it first goes back over
    road it has already driven (None if it never does).

    A segment is the same road as an earlier one when its two ends match, in either order, to `decimals` places of
    the line's units. A routed line that turns back runs over the very nodes it came along, so they match exactly.
    """
    xy = np.asarray(xy, dtype=float)
    keys = np.round(xy, decimals)
    seen: set[tuple[float, ...]] = set()
    length, first = 0.0, None
    for i in range(len(xy) - 1):
        a, b = tuple(keys[i]), tuple(keys[i + 1])
        if a == b:
            continue
        key = (*min(a, b), *max(a, b))
        if key in seen:
            length += float(np.hypot(*(xy[i + 1] - xy[i])))
            if first is None:
                first = i
        else:
            seen.add(key)
    return length, first


def distance_to_polyline(points: np.ndarray, line: np.ndarray) -> np.ndarray:
    """Each point's distance to the polyline, exactly, through a spatial index of its segments (63,000 points
    against a 63 km road: 1.6 s, against 25 s comparing every point with every segment)."""
    import shapely

    line = np.asarray(line, dtype=float)
    if len(line) < 2:
        return np.hypot(*(np.asarray(points, float) - line[:1]).T)
    segments = shapely.linestrings(np.stack([line[:-1], line[1:]], axis=1))
    _, dist = shapely.STRtree(segments).query_nearest(shapely.points(np.asarray(points, float)),
                                                      return_distance=True, all_matches=False)
    return dist


def fillet(xy: np.ndarray, radius: float = CORNER_RADIUS_M, *, min_deg: float = CORNER_MIN_DEG,
           max_deg: float = REVERSAL_DEG) -> tuple[np.ndarray, np.ndarray]:
    """Round each corner node (a turn between `min_deg` and `max_deg` at one node) into a circular arc.

    The arc meets the road `radius * tan(turn / 2)` before and after the node, or less where the next
    corner or an end of the route is closer, in which case it is tighter than `radius`. Returns the new
    polyline and, for each of its segments, the input segment it came from.
    """
    xy = np.asarray(xy, dtype=float)
    keep = np.concatenate([[True], np.hypot(*np.diff(xy, axis=0).T) > 1e-6])
    pts = xy[keep]
    seg_of = np.flatnonzero(keep)[:-1]  # input segment for each segment of `pts`
    if len(pts) < 3:
        return xy, np.arange(max(len(xy) - 1, 0))
    seg = np.diff(pts, axis=0)
    h = np.arctan2(seg[:, 1], seg[:, 0])
    turn = np.abs(np.angle(np.exp(1j * np.diff(h))))  # at pts[1:-1]
    corners = [i + 1 for i in np.flatnonzero((turn >= np.radians(min_deg)) & (turn <= np.radians(max_deg)))]
    if not corners:
        return pts, seg_of
    s = cumulative(pts)
    want = {c: radius * np.tan(turn[c - 1] / 2) for c in corners}
    for a, b in zip(corners, corners[1:]):  # neighbouring corners share the road between them
        gap = s[b] - s[a]
        if want[a] + want[b] > gap:
            want[a], want[b] = min(want[a], gap / 2), min(want[b], gap / 2)
    want[corners[0]] = min(want[corners[0]], s[corners[0]] * END_SHARE)
    want[corners[-1]] = min(want[corners[-1]], (s[-1] - s[corners[-1]]) * END_SHARE)

    def at(dist):
        k = int(np.clip(np.searchsorted(s, dist, side="right") - 1, 0, len(pts) - 2))
        f = (dist - s[k]) / max(s[k + 1] - s[k], 1e-12)
        return pts[k] + (pts[k + 1] - pts[k]) * f, k

    out, src = [pts[0]], []
    done_to = 0.0
    for c in corners:
        t = want[c]
        p_in, k_in = at(s[c] - t)
        p_out, _ = at(s[c] + t)
        d_in, d_out = pts[c] - p_in, p_out - pts[c]
        if t < 0.05 or np.linalg.norm(d_in) < 1e-6 or np.linalg.norm(d_out) < 1e-6:
            continue
        d_in, d_out = d_in / np.linalg.norm(d_in), d_out / np.linalg.norm(d_out)
        sweep = float(np.arctan2(d_in[0] * d_out[1] - d_in[1] * d_out[0], d_in @ d_out))  # + = left
        if abs(sweep) < 1e-3:
            continue
        for m in range(1, len(pts)):  # input nodes before the arc
            if done_to < s[m] < s[c] - t - 1e-6:
                out.append(pts[m])
                src.append(seg_of[m - 1])
        out.append(p_in)
        src.append(seg_of[k_in])
        r = t / np.tan(abs(sweep) / 2)
        left = np.array([-d_in[1], d_in[0]]) * np.sign(sweep)
        centre = p_in + left * r
        a0 = np.arctan2(*(p_in - centre)[::-1])
        n = max(int(np.ceil(r * abs(sweep) / ARC_STEP_M)), 2)
        for j in range(1, n + 1):
            a = a0 + sweep * j / n
            out.append(centre + r * np.array([np.cos(a), np.sin(a)]))
            src.append(seg_of[c - 1] if j <= n // 2 else seg_of[c])
        out[-1] = p_out
        done_to = s[c] + t
    for m in range(1, len(pts)):
        if s[m] > done_to + 1e-6:
            out.append(pts[m])
            src.append(seg_of[m - 1])
    return np.array(out), np.array(src, dtype=np.int64)


def smooth(polyline: np.ndarray, *, step: float = 1.0, sigma_m: float = 0.3, dense_m: float = 2.0,
           corner_radius_m: float = CORNER_RADIUS_M, closed: bool = False, ease: bool = False) -> Centreline:
    """The polyline as a smooth line with a station every `step` metres. `closed`: a circuit (`core.circuit`), whose
    last point is its first, on a straight: the spline is periodic, so the road runs through the join as it does
    anywhere, and the whole loop is scaled about its middle by the part of a step its length is out (under 0.1 m
    anywhere, for a step of 1 m), so its last station is its first and every step is a whole one. `ease`: also widen
    what comes out too tight to drive (`ease_tight`); a line with nothing that tight is the same either way."""
    polyline = np.asarray(polyline, dtype=float)
    rounded, rounded_src = fillet(polyline, corner_radius_m)
    dense, u, src = resample(rounded, dense_m)
    src = rounded_src[np.clip(src, 0, len(rounded_src) - 1)]
    if len(dense) < 8:
        raise ValueError("route too short to build a track")
    tck, _ = splprep([dense[:, 0], dense[:, 1]], u=u, s=len(dense) * sigma_m**2, k=5,
                     per=1 if closed else 0)

    s, uu, xy, heading, curvature = _evaluate(tck, 0.0, u[-1], step, closed)
    eased = ease_tight(xy, curvature, step, closed=closed) if ease else None
    if eased is not None:
        lead = 0 if closed else EASE_LEAD_M
        out = np.arange(1, lead + 1)[:, None]
        line = np.vstack([eased[0] - out[::-1] * _unit(eased[1] - eased[0]), eased,
                          eased[-1] + out * _unit(eased[-1] - eased[-2])])
        along = cumulative(line)
        tck, _ = splprep(line.T, u=along, s=len(line) * EASE_SIGMA_M**2, k=5, per=1 if closed else 0)
        own = along[lead:len(line) - lead]  # without the leads
        s, at, xy, heading, curvature = _evaluate(tck, own[0], own[-1], step, closed)
        uu = np.interp(at, own, uu)
    source = src[np.clip(np.searchsorted(u, uu, side="right") - 1, 0, len(src) - 1)]
    dev = float(distance_to_polyline(xy, polyline).max())
    return Centreline(s=s, xy=xy, heading=heading, curvature=curvature, source_index=source, max_deviation_m=dev)


def _evaluate(tck, start: float, end: float, step: float, closed: bool) -> tuple[np.ndarray, ...]:
    """A fitted spline between two values of its parameter at true `step` arc-length steps (`smooth`'s `closed`): the
    distances, the parameter, the points, the heading and the curvature."""
    # The spline's parameter is the input's arc length, not the smoothed curve's.
    # Tabulate true arc length on a fine grid, then invert it for exact 1 m steps.
    fine = np.linspace(start, end, int((end - start) / 0.25) + 2)
    fx, fy = splev(fine, tck)
    arc = cumulative(np.column_stack([fx, fy]))
    s = np.arange(0.0, arc[-1], step)
    scale = 1.0
    if closed:
        n = max(int(round(arc[-1] / step)), 1)
        scale = n * step / arc[-1]
        s = np.arange(n + 1) * step
        arc = arc * scale
    uu = np.interp(s, arc, fine)

    x, y = splev(uu, tck)
    dx, dy = splev(uu, tck, der=1)
    ddx, ddy = splev(uu, tck, der=2)
    xy = np.column_stack([x, y])
    heading = np.unwrap(np.arctan2(dy, dx))
    curvature = (dx * ddy - dy * ddx) / np.maximum((dx * dx + dy * dy) ** 1.5, 1e-12)
    if closed:
        middle = xy[:-1].mean(axis=0)
        xy = middle + (xy - middle) * scale
        curvature = curvature / scale
        # The last station is the first, to the last bit, whole turns of heading apart.
        xy[-1], curvature[-1] = xy[0], curvature[0]
        heading[-1] = heading[0] + 2 * np.pi * np.round((heading[-1] - heading[0]) / (2 * np.pi))
    return s, uu, xy, heading, curvature


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.hypot(*v)), 1e-9)


def ease_tight(xy: np.ndarray, curvature: np.ndarray, step: float = 1.0, *,
               closed: bool = False) -> np.ndarray | None:
    """The line with its stretches tighter than EASE_RADIUS_M eased to that, or None where none is or can be.

    The spline spends its allowance over the whole route, so a curve the map draws at 8 m can come out at 4 m, mostly
    at the route's very ends or where a corner has another bend right beside it. Each such stretch is redrawn as the
    nearest line that is wide enough, or nearly (EASE_LESS_M). Where even that would move the road more than
    EASE_SHIFT_M, the bend really is that tight: it's left alone, for validation to judge. `closed`: a circuit, whose
    join keeps its place."""
    at = np.flatnonzero(np.abs(curvature) > 1.0 / EASE_RADIUS_M)
    if not len(at):
        return None
    out, changed = np.array(xy, dtype=float), False
    reach = int(np.ceil(EASE_REACH_M / step))
    for group in np.split(at, np.flatnonzero(np.diff(at) > 2 * reach) + 1):
        lo, hi = max(int(group[0]) - reach, 0), min(int(group[-1]) + reach + 1, len(xy))
        for radius in (EASE_RADIUS_M, *EASE_LESS_M):
            line = _widen(out[lo:hi], step, radius, fixed_start=closed or lo > 0, fixed_end=closed or hi < len(xy))
            if line is not None:
                out[lo:hi], changed = line, True
                break
    return out if changed else None


def _widen(was: np.ndarray, step: float, radius: float, *, fixed_start: bool, fixed_end: bool) -> np.ndarray | None:
    """The line nearest `was` (points `step` apart) that turns no harder than `radius`, and changes its turning
    gradually; None if it would lie more than EASE_SHIFT_M off, or can't be made that wide. A fixed end keeps its place
    and direction."""
    # About its own start: the solver stops at steps small against the coordinates, and at the region's northings (5 to
    # 9 million metres) that was half a metre, with the bend still tight (Dec 2026).
    origin = was[0].copy()
    was = was - origin
    keep = 3  # points held at a fixed end: its place, direction and curvature
    free = np.ones(len(was), dtype=bool)
    if fixed_start:
        free[:keep] = False
    if fixed_end:
        free[-keep:] = False
    if free.sum() < 2 * keep:
        return None
    line = was.copy()
    limit = 1.0 / (radius * 1.03)

    def turning() -> tuple[np.ndarray, np.ndarray]:
        d = np.diff(line, axis=0)
        length = np.maximum(np.hypot(*d.T), 1e-6)
        cross, dot = d[:-1, 0] * d[1:, 1] - d[:-1, 1] * d[1:, 0], (d[:-1] * d[1:]).sum(axis=1)
        return np.arctan2(cross, dot) / ((length[1:] + length[:-1]) / 2), length

    def off(p: np.ndarray) -> np.ndarray:
        line[free] = p.reshape(-1, 2)
        k, length = turning()
        return np.concatenate([0.1 * (line - was)[free].ravel(),        # stay near
                               60.0 * np.maximum(np.abs(k) - limit, 0),  # wide enough
                               3.0 * np.diff(k),                         # no jerk of the wheel
                               1.0 * np.diff(length)])                   # points evenly spaced

    line[free] = least_squares(off, was[free].ravel(), method="trf", max_nfev=100).x.reshape(-1, 2)
    wide = np.abs(turning()[0]).max() <= 1.0 / (radius * 0.98)
    return line + origin if wide and distance_to_polyline(line, was).max() <= EASE_SHIFT_M else None


def normals(heading: np.ndarray) -> np.ndarray:
    """Unit vectors pointing to the LEFT of the direction of travel."""
    return np.column_stack([-np.sin(heading), np.cos(heading)])
