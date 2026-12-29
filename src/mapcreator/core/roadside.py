"""Guard rails where the ground falls away steeply beside the road.

Real hill roads have W-beam rails on the outside of drops. Without them a
car that runs wide tumbles down a DEM embankment, so they matter for driving
as well as looks. Placement comes from the DEM:
- Compare the road edge with the ground 7 m beyond it, on each side.
- Where it falls away by more than DROP_M, put up a rail.
- Smooth the readings, close short gaps, drop short runs, and extend each
  run a little, as a road authority would.
- On the route's own bridges (`bridge_mask`), a rail on both sides wherever
  the deck stands BRIDGE_GAP_M or more above the ground the DEM shows under
  it, on any DEM: today a bridge is built as an embankment whose sides fall to
  that ground, and a coarse DEM gets no other rails.

Each run gets two meshes:
- `RAIL_*`: the visible beam and posts, visual only.
- `1WALL_RAIL_*`: an invisible, taller collision wall at the same line. Any
  physics mesh named WALL is a solid barrier in AC.

Where a road authority has surveyed its barriers (`core.road_survey`), its survey says where they stand and which are
concrete or wire rope instead of rail (`guard_rails(kinds=)`).

Both ends of the road are closed too (`end_walls`): an invisible wall across
the road and well past its verges, so no car, and no AI that turns round at the
end of its line, drives off the end of the generated world. Where the road comes
back past its own end, the wall stops short of that other part of it.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_closing, binary_dilation, binary_opening, median_filter

from mapcreator.core import road_survey
from mapcreator.core.scene import LocalFrame, Mesh

RAIL, CONCRETE, WIRE = (road_survey.CODES[k] for k in (road_survey.RAIL, road_survey.CONCRETE, road_survey.WIRE))
PROBE_BEYOND_EDGE_M = 7.0
DROP_M = 2.0
RAIL_OFFSET_M = 1.0  # from the road edge, on the verge
SIDE_ROAD_CLEAR_M = 0.5  # and at least this far from a side road's edge, wherever it stands
# Sample points per rail mesh: the visual rail has 10 vertices a sample, so this stays well under 65,535.
MAX_RAIL_POINTS = 4000
VERGE_FALL = 0.06
MERGE_GAP_M = 16.0
MIN_RUN_M = 24.0
EXTEND_M = 8.0
STEP_M = 2.0
BEAM = (0.45, 0.75)  # metres above the verge
POST_W = 0.12
COLLIDER = (-0.3, 1.0)
# A concrete barrier's section, (metres towards the road from its middle, metres up): an 820 mm high F-shape, drawn the
# same on both faces; and a wire rope one's four ropes on thin posts. Shapes are typical, not surveyed.
CONCRETE_SECTION = ((-0.30, -0.2), (-0.30, 0.075), (-0.18, 0.255), (-0.11, 0.82), (0.11, 0.82), (0.18, 0.255),
                    (0.30, 0.075), (0.30, -0.2))
CONCRETE_MATERIAL = "bridge_concrete"  # `crossing_roads.CONCRETE`
WIRE_ROPES_M = (0.48, 0.56, 0.64, 0.72)
WIRE_ROPE_W = 0.02
WIRE_POST_W = 0.06
END_WALL_INSET_M = 1.0  # from each end of the road
END_WALL_HALF_M = 30.0  # either side of the centreline: the road, its verges and some terrain
END_WALL_CLEAR_M = 1.5  # it stops this far short of the edge of another part of the road,
END_WALL_APART_M = 20.0  # which is one this far from the end or more, along the road (more on a very wide one)
END_WALL = (-1.0, 3.0)  # below the lower and above the higher of road and ground
BRIDGE_GAP_M = 1.5  # a tagged bridge whose deck stands this far above the DEM's ground somewhere gets rails


def rail_mask(s: np.ndarray, drop: np.ndarray) -> np.ndarray:
    step = s[1] - s[0] if len(s) > 1 else 1.0
    d = median_filter(np.nan_to_num(drop, nan=0.0), size=max(int(10 / step) | 1, 3))
    m = d > DROP_M
    m = binary_closing(m, structure=np.ones(max(int(MERGE_GAP_M / step), 1)))
    m = binary_opening(m, structure=np.ones(max(int(MIN_RUN_M / step), 1)))
    return binary_dilation(m, structure=np.ones(2 * max(int(EXTEND_M / step), 1) + 1))


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    return list(zip(edges[::2], edges[1::2] - 1))


def rail_masks(s, xy, z, heading, half_l, half_r, slope_l, slope_r, dem_sample,
               allowed: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Where a guard rail runs on each side ("L", "R"), station by station."""
    nrm = np.column_stack([-np.sin(heading), np.cos(heading)])
    out = {}
    for side, sign, half, slope in (("L", 1.0, half_l, slope_l), ("R", -1.0, half_r, slope_r)):
        edge_h = z - slope * half
        probe = xy + nrm * (sign * (half + PROBE_BEYOND_EDGE_M))[:, None]
        mask = rail_mask(s, edge_h - dem_sample(probe[:, 0], probe[:, 1]))
        out[side] = mask & allowed if allowed is not None else mask
    return out


def bridge_mask(s: np.ndarray, bridge: np.ndarray, gap: np.ndarray, min_gap_m: float = BRIDGE_GAP_M) -> np.ndarray:
    """Stations that get a rail on both sides for the route's own bridges: each run of `bridge` stations (a tagged
    bridge) whose `gap` (the profile's height over the DEM's ground under it; NaN where the DEM has none, over the
    sea) reaches `min_gap_m` anywhere, extended EXTEND_M past each end, as the approach rail runs into the barrier."""
    bridge = np.asarray(bridge, dtype=bool)
    out = np.zeros(len(bridge), dtype=bool)
    gap = np.nan_to_num(np.asarray(gap, dtype=float), nan=np.inf)
    for i0, i1 in _runs(bridge):
        if gap[i0:i1 + 1].max() >= min_gap_m:
            out[i0:i1 + 1] = True
    if not out.any():
        return out
    step = s[1] - s[0] if len(s) > 1 else 1.0
    return binary_dilation(out, structure=np.ones(2 * max(int(EXTEND_M / step), 1) + 1))


def clear_mouths(masks: dict[str, np.ndarray], mouths: dict[str, np.ndarray], s: np.ndarray
                 ) -> tuple[dict[str, np.ndarray], dict]:
    """The rail masks with each side's side-road mouths cut out (`core.junctions.masks`), and the metres taken out.

    Cut after `rail_mask` has closed gaps and extended its runs, so a mouth stays open: a real rail ends at a junction.
    A piece left shorter than MIN_RUN_M goes too, rather than stand alone beside the mouth.
    """
    step = float(s[1] - s[0]) if len(s) > 1 else 1.0
    out, removed = {}, {}
    for side, mask in masks.items():
        mouth = mouths[side]
        kept = mask & ~mouth
        for i0, i1 in _runs(kept):
            cut = (i0 > 0 and mouth[i0 - 1]) or (i1 + 1 < len(mouth) and mouth[i1 + 1])
            if cut and (i1 - i0 + 1) * step < MIN_RUN_M:
                kept[i0:i1 + 1] = False
        out[side] = kept
        removed[side] = round(float((mask & ~kept).sum() * step), 1)
    return out, removed


def rail_places(xy, heading, half_l, half_r, behind: dict | None = None) -> dict[str, np.ndarray]:
    """Where a rail stands, or would, at each station on each side: RAIL_OFFSET_M beyond the road's edge, or where
    `behind` (as `guard_rails` takes it) puts it."""
    nrm = np.column_stack([-np.sin(heading), np.cos(heading)])
    out = {}
    for side, sign, half in (("L", 1.0, half_l), ("R", -1.0, half_r)):
        beyond = np.full(len(half), RAIL_OFFSET_M)
        if behind is not None:
            off = np.asarray(behind[side][0], float)
            beyond = np.where(np.isfinite(off), off, beyond)
        out[side] = np.asarray(xy, float) + nrm * (sign * (np.asarray(half, float) + beyond))[:, None]
    return out


def guard_rails(s, xy, z, heading, half_l, half_r, slope_l, slope_r, dem_sample, frame: LocalFrame,
                allowed: np.ndarray | None = None, masks: dict | None = None,
                behind: dict | None = None, kinds: dict | None = None) -> tuple[list[Mesh], dict]:
    """Guard rails where the ground drops beside the road (`rail_masks`, or `masks`). `behind`, per side: (metres
    beyond the road's edge, height above it) per station where a rail stands elsewhere than RAIL_OFFSET_M out on the
    verge (finite there): a kerbed town road's, behind its footpath (`core.kerbs`), or one surveyed elsewhere. `kinds`, per
    side: each station's kind of barrier (`road_survey.CODES`), or None where all are rails."""
    nrm = np.column_stack([-np.sin(heading), np.cos(heading)])
    meshes: list[Mesh] = []
    stats = {}
    step = s[1] - s[0] if len(s) > 1 else 1.0
    stride = max(int(round(STEP_M / step)), 1)
    if masks is None:
        masks = rail_masks(s, xy, z, heading, half_l, half_r, slope_l, slope_r, dem_sample, allowed)
    for side, sign, half, slope in (("L", 1.0, half_l, slope_l), ("R", -1.0, half_r, slope_r)):
        edge_h = z - slope * half
        mask = masks[side]
        kind = np.asarray(kinds[side]) if kinds is not None else np.full(len(s), RAIL)
        runs = [(a, b) for i0, i1 in _runs(mask) for a, b in _by_kind(kind, i0, i1)]
        stats[side] = {"runs": len(runs), "metres": round(float(mask.sum() * step), 1)}
        for k, (i0, i1) in enumerate(runs):
            idx = np.arange(i0, i1 + 1, stride)
            if idx[-1] != i1:
                idx = np.append(idx, i1)
            if len(idx) < 2:
                continue
            # A very long run is cut into pieces that share their end points, so each mesh stays under the
            # vertex limit and the rail stays continuous. A run of ordinary length keeps its plain name.
            for p, start in enumerate(range(0, len(idx) - 1, MAX_RAIL_POINTS - 1)):
                part = idx[start:start + MAX_RAIL_POINTS]
                name = f"{side}{k:03d}" + (f"_{p}" if p else "")
                beyond = np.full(len(part), RAIL_OFFSET_M)
                base = edge_h[part] - RAIL_OFFSET_M * VERGE_FALL
                if behind is not None:
                    b_off, b_h = (np.asarray(a, float)[part] for a in behind[side])
                    use = np.isfinite(b_off)
                    beyond = np.where(use, b_off, beyond)
                    base = np.where(use, edge_h[part] + np.where(use, b_h, 0.0), base)
                off = (half[part] + beyond) * sign
                line = xy[part] + nrm[part] * off[:, None]
                draw = {CONCRETE: _concrete_visual, WIRE: _wire_visual}.get(int(kind[i1]), _rail_visual)
                meshes.append(draw(f"RAIL_{name}", line, base, frame))
                meshes.append(_collider(f"1WALL_RAIL_{name}", line, base, frame))
    return meshes, stats


def _by_kind(kind: np.ndarray, i0: int, i1: int) -> list[tuple[int, int]]:
    """A barrier's run cut where its kind changes. Two pieces share a station, so nothing gets between them; a piece's
    kind is its last station's."""
    cuts = [i0, *(np.flatnonzero(np.diff(kind[i0:i1 + 1])) + i0), i1]
    return [(a, b) for a, b in zip(cuts, cuts[1:]) if b > a]


def end_walls(s, xy, z, heading, dem_sample, frame: LocalFrame, half_l=None, half_r=None) -> list[Mesh]:
    """Invisible walls across the start and the end of the road (`1WALL_END_START`, `1WALL_END_FINISH`). `half_l` and
    `half_r`, the road's half widths, keep each off any other part of the road that passes the end (`_end_wall_reach`):
    there's none at an end that lies on such a part."""
    out = []
    offs = np.linspace(-END_WALL_HALF_M, END_WALL_HALF_M, 31)
    for name, at in (("1WALL_END_START", s[0] + END_WALL_INSET_M), ("1WALL_END_FINISH", s[-1] - END_WALL_INSET_M)):
        k = int(np.clip(np.searchsorted(s, at), 0, len(s) - 1))
        h = float(heading[k])
        across = np.array([-np.sin(h), np.cos(h)])
        reach = offs
        if half_l is not None and half_r is not None:
            sides = _end_wall_reach(s, xy, np.fmax(half_l, half_r), k, across)
            if sides is None:
                continue
            if min(sides) < END_WALL_HALF_M:
                reach = np.concatenate([[-sides[1]], offs[(offs > -sides[1]) & (offs < sides[0])], [sides[0]]])
        line = xy[k] + reach[:, None] * across
        ground = np.asarray(dem_sample(line[:, 0], line[:, 1]), dtype=float)
        ground = np.where(np.isfinite(ground), ground, z[k])
        lo = np.minimum(ground, z[k]) + END_WALL[0]
        hi = np.maximum(ground, z[k]) + END_WALL[1]
        pos, uv, tri = _strip(line, lo, hi, frame, 4.0)
        along = np.tile([np.cos(h), 0.0, -np.sin(h)], (len(pos), 1))  # facing along the road, in AC axes
        out.append(Mesh(name, "rail", pos.astype(np.float32), along.astype(np.float32), uv.astype(np.float32), tri,
                        renderable=False))
    return out


def _end_wall_reach(s, xy, half, k: int, across: np.ndarray) -> tuple[float, float] | None:
    """How far to the left and to the right of station `k` its end's wall runs: END_WALL_HALF_M, or to where it comes
    within END_WALL_CLEAR_M of the edge of another part of the road. None where the end itself is that near one."""
    keep = np.asarray(half, float) + END_WALL_CLEAR_M
    other = np.abs(np.asarray(s, float) - s[k]) >= np.maximum(END_WALL_APART_M, 2.0 * keep)
    d, keep = np.asarray(xy, float)[other] - xy[k], keep[other]
    if (np.hypot(*d.T) < keep).any():
        return None
    off, along = d @ across, d @ np.array([across[1], -across[0]])
    hit = np.abs(along) < keep  # the wall's line, however long, comes too near these stations,
    off, near = off[hit], np.sqrt(keep[hit] ** 2 - along[hit] ** 2)  # this far before them
    return tuple(min([END_WALL_HALF_M, *(sign * off - near)[sign * off > 0.0]]) for sign in (1.0, -1.0))


def _strip(line: np.ndarray, lo: np.ndarray, hi: np.ndarray, frame: LocalFrame, uv_len: float):
    """A vertical ribbon along `line` between heights lo and hi, both windings, shared vertices."""
    n = len(line)
    bottom = frame.to_ac(line[:, 0], line[:, 1], lo)
    top = frame.to_ac(line[:, 0], line[:, 1], hi)
    pos = np.empty((2 * n, 3))
    pos[0::2], pos[1::2] = bottom, top
    dist = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    uv = np.empty((2 * n, 2))
    uv[0::2, 0], uv[1::2, 0] = dist / uv_len, dist / uv_len
    uv[0::2, 1], uv[1::2, 1] = 1.0, 0.0
    i = np.arange(n - 1) * 2
    front = np.concatenate([np.column_stack([i, i + 2, i + 1]), np.column_stack([i + 1, i + 2, i + 3])])
    tri = np.concatenate([front, front[:, [0, 2, 1]]])
    return pos, uv, tri


def _concrete_visual(name: str, line: np.ndarray, base: np.ndarray, frame: LocalFrame) -> Mesh:
    """A concrete barrier: its section swept along the line, flat shaded, with its ends closed."""
    t = np.gradient(line, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    n = np.column_stack([-t[:, 1], t[:, 0]])
    dist = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    pos, uv, tri, normal, count = [], [], [], [], 0
    up = 0.0
    for (x0, y0), (x1, y1) in zip(CONCRETE_SECTION, CONCRETE_SECTION[1:]):
        face = np.empty((2 * len(line), 3))
        for k, (x, y) in enumerate(((x0, y0), (x1, y1))):
            p = line + n * x
            face[k::2] = frame.to_ac(p[:, 0], p[:, 1], base + y)
        width = float(np.hypot(x1 - x0, y1 - y0))
        out = np.array([y0 - y1, x1 - x0]) / width  # across and up, away from the barrier's middle
        nx = n * out[0]
        flat = np.repeat(np.column_stack([nx[:, 0], np.full(len(line), out[1]), -nx[:, 1]]), 2, axis=0)
        i = np.arange(len(line) - 1) * 2
        quads = np.concatenate([np.column_stack([i, i + 2, i + 1]), np.column_stack([i + 1, i + 2, i + 3])])
        pos.append(face)
        uv.append(np.column_stack([np.repeat(dist / 4.0, 2), np.tile([up / 4.0, (up + width) / 4.0], len(line))]))
        normal.append(flat)
        tri.append(quads + count)
        count += len(face)
        up += width
    for k, sign in ((0, -1.0), (len(line) - 1, 1.0)):
        p = np.array([frame.to_ac(*(line[[k]] + n[[k]] * x).T, base[[k]] + y)[0] for x, y in CONCRETE_SECTION])
        pos.append(p)
        uv.append(np.array(CONCRETE_SECTION) / 4.0)
        normal.append(np.tile([sign * t[k, 0], 0.0, -sign * t[k, 1]], (len(p), 1)))
        # The section isn't convex: its two halves are fans about the top's corners.
        tri.append(np.array([[3, 0, 1], [3, 1, 2], [4, 6, 7], [4, 5, 6], [3, 4, 7], [3, 7, 0]]) + count)
        count += len(p)
    pos, normal, tri = np.concatenate(pos), np.concatenate(normal), np.concatenate(tri)
    # Each triangle wound to face its normal.
    cross = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
    away = (cross * normal[tri[:, 0]]).sum(axis=1) < 0
    tri[away] = tri[away][:, [0, 2, 1]]
    return Mesh(name, CONCRETE_MATERIAL, pos.astype(np.float32), normal.astype(np.float32),
                np.concatenate(uv).astype(np.float32), tri.astype(np.int64))


def _wire_visual(name: str, line: np.ndarray, base: np.ndarray, frame: LocalFrame) -> Mesh:
    """A wire rope barrier: its ropes as thin ribbons, and a thin post at each sample."""
    parts = [_strip(line, base + h - WIRE_ROPE_W / 2, base + h + WIRE_ROPE_W / 2, frame, 4.0) for h in WIRE_ROPES_M]
    posts = _posts(line, base - 0.15, base + WIRE_ROPES_M[-1] + 0.04, WIRE_POST_W, frame)
    pos, uv, tri, count = [], [], [], 0
    for p, u, t in parts + posts:
        pos.append(p)
        uv.append(u)
        tri.append(t + count)
        count += len(p)
    pos = np.concatenate(pos)
    return Mesh(name, "rail", pos.astype(np.float32), np.tile([0.0, 1.0, 0.0], (len(pos), 1)).astype(np.float32),
                np.concatenate(uv).astype(np.float32), np.concatenate(tri).astype(np.int64))


def _posts(line, lo, hi, width: float, frame: LocalFrame) -> list[tuple]:
    """A thin crossed pair of quads at each point of `line`."""
    d = np.diff(line, axis=0)
    t = np.vstack([d, d[-1:]])
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    out = []
    for vec in (t, np.column_stack([-t[:, 1], t[:, 0]])):
        a, b = line - vec * width / 2, line + vec * width / 2
        quad = np.stack([frame.to_ac(a[:, 0], a[:, 1], lo), frame.to_ac(b[:, 0], b[:, 1], lo),
                         frame.to_ac(b[:, 0], b[:, 1], hi), frame.to_ac(a[:, 0], a[:, 1], hi)], axis=1)
        v = np.arange(len(line))[:, None] * 4 + np.arange(4)[None, :]
        front = np.concatenate([v[:, [0, 1, 2]], v[:, [0, 2, 3]]])
        out.append((quad.reshape(-1, 3), np.tile([[0.0, 1.0], [0.05, 1.0], [0.05, 0.0], [0.0, 0.0]], (len(line), 1)),
                    np.concatenate([front, front[:, [0, 2, 1]]])))
    return out


def _rail_visual(name: str, line: np.ndarray, base: np.ndarray, frame: LocalFrame) -> Mesh:
    pos, uv, tri = _strip(line, base + BEAM[0], base + BEAM[1], frame, 4.0)
    parts_pos, parts_uv, parts_tri = [pos], [uv], [tri]
    count = len(pos)
    # Posts at each sample, from just below the verge to the beam top.
    for p, u, v in _posts(line, base - 0.15, base + BEAM[1], POST_W, frame):
        parts_pos.append(p)
        parts_uv.append(u)
        parts_tri.append(v + count)
        count += len(p)
    positions = np.concatenate(parts_pos)
    normals = np.tile([0.0, 1.0, 0.0], (len(positions), 1))
    return Mesh(name, "rail", positions.astype(np.float32), normals.astype(np.float32),
                np.concatenate(parts_uv).astype(np.float32), np.concatenate(parts_tri).astype(np.int64))


def _collider(name: str, line: np.ndarray, base: np.ndarray, frame: LocalFrame) -> Mesh:
    pos, uv, tri = _strip(line, base + COLLIDER[0], base + COLLIDER[1], frame, 4.0)
    d = np.diff(line, axis=0)
    t = np.vstack([d, d[-1:]])
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    side = np.repeat(np.column_stack([-t[:, 1], np.zeros(len(t)), -t[:, 0]]), 2, axis=0)  # horizontal, in AC axes
    return Mesh(name, "rail", pos.astype(np.float32), side.astype(np.float32), uv.astype(np.float32), tri,
                renderable=False)
