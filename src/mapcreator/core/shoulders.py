"""Sealed shoulders: the strip of seal between the painted edge line and the grass, as wide as a road authority's survey
says (`core.road_survey`). Nothing else gives one: OpenStreetMap's `shoulder` tags aren't read (`docs/data-sources.md`,
"A road survey beside OpenStreetMap"), and a road without a survey has none.

**The road itself doesn't change.** Its edge (`half_left`, `half_right`) stays at the edge line, so the lanes, the AI's
line and the side roads' mouths are where they were. The shoulder takes the inner part of the verge in the road's ribbon
(`mesh.Ribbon`), on the verge's own slope, and the grass keeps the rest. It's named as road (`1ROAD_SH###`), so it
drives as road.

**How wide** (`widths`): the middle of the survey's band, eased along the road. It stops GRASS_M short of the verge's
outer edge, so a shoulder the survey has as 2.4 m or more is drawn narrower than it is.

**What stands beside the road** stands behind it: guide posts and barriers (`behind`), and the posts of signals, signs,
bus stops and street lights (`posts`).

**Where there's none:** an unsealed road, a kerbed stretch, a bridge's or a tunnel's kerb strip, and a side road's mouth.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d

from mapcreator.core.road_survey import STANDARD_M
from mapcreator.core.mesh import CHUNK_M, VERGE_M, Ribbon, soup_meshes
from mapcreator.core.scene import LocalFrame, Mesh
from mapcreator.core.section import STYLES, is_unsealed
from mapcreator.core.stubs import TEXTURE_WIDTH_M, THROAT_U
from mapcreator.core.textures import ROAD_TILE_M

GRASS_M = 0.3  # of the verge left as grass beside the widest shoulder
LEAST_M = 0.2  # a shoulder narrower than this isn't drawn
BEHIND_M = 0.2  # a barrier or a guide post stands this far behind the seal
POST_BEHIND_M = 0.35  # and the middle of a signal's, sign's, bus stop's or street light's post: its box is off the seal
TAPER_M = 15.0  # it narrows to nothing over this towards a side road's mouth, a bridge or a kerb
EASE_M = 15.0  # a shoulder's width changes over this
GRASS_UV_M = 6.0  # the verge's own (`mesh.ribbon_meshes`)


def widths(s, along) -> dict[str, np.ndarray]:
    """Each side's sealed shoulder in metres per station, from a survey (`road_survey.Along`): 0 where it has none."""
    s = np.asarray(s, float)
    step = float(np.median(np.diff(s))) if len(s) > 1 else 1.0
    size = max(int(round(EASE_M / step)), 1)
    return {k: np.maximum(uniform_filter1d(np.nan_to_num((np.asarray(lo, float) + np.asarray(hi, float)) / 2, nan=0.0),
                                           size, mode="nearest"), 0.0).round(6)
            for k, (lo, hi) in along.shoulder.items()}


def behind(width: np.ndarray) -> np.ndarray:
    """How far beyond the road's edge a post or a rail stands on the verge at the least, clear of a shoulder of `width`."""
    return np.clip(np.minimum(width, VERGE_M - GRASS_M) + BEHIND_M, STANDARD_M, VERGE_M)


def posts(width: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """How far beyond the road's edge the middle of a signal's, sign's, bus stop's or street light's post stands at the
    least, per side and station (`signals._Road`'s `clear`): behind a shoulder of `width`, 0 where there's none."""
    return {k: np.where(w >= LEAST_M, np.minimum(w, VERGE_M - GRASS_M) + POST_BEHIND_M, 0.0) for k, w in width.items()}


def intervals(s, width: dict[str, np.ndarray], reverse: bool) -> list[tuple[float, float, float]]:
    """(from, to, metres) along a layout of each stretch with a shoulder on either side, and how wide it's drawn at the
    most: the ground a timing gate and a stage board reach past (`layout.gate_ends`' `wider`)."""
    s = np.asarray(s, float)
    wide = np.minimum(np.maximum(width["L"], width["R"]), VERGE_M - GRASS_M)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], (wide >= LEAST_M).astype(int), [0]])))
    out = []
    for a, b in zip(edges[::2], edges[1::2] - 1):
        # From the station before to the one after, as the shoulder narrows to nothing between them.
        lo, hi = float(s[max(a - 1, 0)]), float(s[min(b + 1, len(s) - 1)])
        out.append(((s[-1] - hi, s[-1] - lo) if reverse else (lo, hi)) + (float(wide[a:b + 1].max()),))
    return sorted(out)


def seal(rb: Ribbon, s, width: dict[str, np.ndarray], style, blocked: dict[str, np.ndarray]) -> tuple[dict, dict]:
    """Each side's shoulder as drawn, per station (no wider than the verge has room for), and the quads between stations
    whose verge it takes (`ribbon_meshes(kerb=)`'s). `blocked`, per side: the quads whose verge is something else or
    cut away, which a shoulder narrows to nothing towards (TAPER_M)."""
    s = np.asarray(s, float)
    loose = is_unsealed(np.asarray(style))
    drawn, on = {}, {}
    for k, w in width.items():
        edge, verge = _edges(rb, k)
        room = np.hypot(rb.e[:, verge] - rb.e[:, edge], rb.n[:, verge] - rb.n[:, edge]) - GRASS_M
        w = np.minimum(np.asarray(w, float), room)
        off = np.flatnonzero(blocked[k])
        ends = np.unique(np.concatenate([off, off + 1]))
        if len(ends):
            at = np.clip(np.searchsorted(ends, np.arange(len(s))), 1, len(ends) - 1) if len(ends) > 1 else 0
            near = np.minimum(np.abs(s - s[ends[at]]), np.abs(s - s[ends[np.maximum(at - 1, 0)]]))
        else:
            near = np.full(len(s), np.inf)
        drawn[k] = np.where((w >= LEAST_M) & ~loose, w * np.minimum(near / TAPER_M, 1.0), 0.0)
        on[k] = (np.maximum(drawn[k][:-1], drawn[k][1:]) > 0) & ~np.asarray(blocked[k], bool) & ~loose[:-1] & ~loose[1:]
    return drawn, on


def meshes(rb: Ribbon, s, frame: LocalFrame, style, drawn: dict[str, np.ndarray], on: dict[str, np.ndarray]) -> list[Mesh]:
    """The shoulders and what's left of the verge beside them, from `seal`."""
    s, style = np.asarray(s, float), np.asarray(style)
    step = float(s[1] - s[0]) if len(s) > 1 else 1.0
    per = max(int(round(CHUNK_M / step)), 2)
    out = []
    for k, w in drawn.items():
        edge, verge = _edges(rb, k)
        inner, outer = (np.column_stack([rb.e[:, c], rb.n[:, c], rb.h[:, c]]) for c in (edge, verge))
        share = w / np.maximum(np.hypot(*(outer - inner)[:, :2].T), 1e-6)
        middle = inner + (outer - inner) * share[:, None]
        for n, r0 in enumerate(range(0, len(s) - 1, per)):
            rows = np.arange(r0, min(r0 + per, len(s) - 1) + 1)
            here = np.asarray(on[k][rows[:-1]], bool)
            if not here.any():
                continue
            seal_pieces = {}
            for code in np.unique(style[rows[:-1]][here]):
                material = STYLES[int(code)]
                tri = _strip(here & (style[rows[:-1]] == code))
                u0 = THROAT_U[material][0]
                u = np.concatenate([np.full(len(rows), u0), u0 + w[rows] / TEXTURE_WIDTH_M[material]])
                uv = np.column_stack([u, np.tile(s[rows] / ROAD_TILE_M, 2)])
                seal_pieces.setdefault(material, []).append((np.vstack([inner[rows], middle[rows]]), uv, tri))
            for material, pieces in seal_pieces.items():
                letter = "N" if material == "road_plain" else ""
                out += soup_meshes(f"1ROAD_SH{letter}{n:03d}{k}", material, pieces, frame)
            pos = np.vstack([middle[rows], outer[rows]])
            ac = frame.to_ac(*pos.T)
            out += soup_meshes(f"1GRASS_SH{n:03d}{k}", "grass",
                               [(pos, np.column_stack([ac[:, 0], ac[:, 2]]) / GRASS_UV_M, _strip(here))], frame)
    return out


def _edges(rb: Ribbon, side: str) -> tuple[int, int]:
    """The ribbon's columns at the road's edge and the verge's outer edge."""
    return (rb.road_cols.start, rb.road_cols.start - 1) if side == "L" else (rb.road_cols.stop - 1, rb.road_cols.stop)


def _strip(on: np.ndarray) -> np.ndarray:
    """Triangles of a strip of two lines, one after the other in the vertices, on the quads `on`."""
    n = len(on) + 1
    a = np.flatnonzero(on)
    return np.vstack([np.column_stack([a, a + 1, a + n]), np.column_stack([a + 1, a + n + 1, a + n])])
