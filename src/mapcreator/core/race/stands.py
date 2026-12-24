"""A race track's grandstands: rows of benches on a frame, on the footprints OpenStreetMap has (`building=grandstand`).

Only mapped stands are built. Its longer side nearest the track is the front. The rows climb away from it, ROW_M deep
and RISE_M high each, as many as fit the footprint's depth and no more than ROWS_MAX. It has a roof where OSM says so
(`covered=yes`, a `roof:shape` or a `building:part=roof` over it). The rows, their height and the roof's are estimates:
OSM gives none of them.

A stand is solid, and its footprint is this item's zone, so the ordinary building there is left out. Its record's `rows`
are where people may stand (`core.race.crowd`).
"""

from __future__ import annotations

import numpy as np
import shapely

from mapcreator.core import facades
from mapcreator.core.buildings import COLLIDER_M, _Builder
from mapcreator.core.race import Built, Context, Venue
from mapcreator.core.scene import Material

ITEM = "stands"
REACH_M = 120.0  # a stand further from the road than this faces something else
ROW_M, RISE_M = 0.8, 0.4
ROWS_MAX = 30
FRONT_M = 0.9  # the first row's height over the ground
MIN_SIDE_M = 2.0
SINK_M = 0.5
ROOF_M = 3.2  # over the back row
ROOF_THICK_M = 0.25
POST_EVERY_M = 6.0
FRAME, BENCH = "stand_frame", "stand_bench"
PROPERTIES = {"ksAmbient": 0.38, "ksDiffuse": 0.5, "ksSpecular": 0.05, "ksSpecularEXP": 20.0}


def _covered(b: dict, venue: Venue) -> bool:
    tags = b["tags"]
    if tags.get("covered") == "yes" or tags.get("roof:shape"):
        return True
    own = shapely.make_valid(shapely.Polygon(b["xy"]))
    return any(p["tags"].get("building:part") == "roof" and shapely.make_valid(shapely.Polygon(p["xy"])).intersects(own)
               for p in venue.buildings if len(p["xy"]) > 3)


def plan(venue: Venue, ctx: Context) -> list[dict]:
    """A record for each stand: its front's two ends, left then right as seen from the track, how deep it is and how
    many rows it has."""
    route, out = shapely.LineString(ctx.xy), []
    for b in venue.buildings:
        if b["tags"].get("building") != "grandstand" or len(b["xy"]) < 4:
            continue
        box = shapely.Polygon(b["xy"]).minimum_rotated_rectangle
        if box.geom_type != "Polygon" or box.distance(route) > REACH_M or box.intersects(ctx.tarmac):
            continue
        ring = np.asarray(shapely.geometry.polygon.orient(box).exterior.coords)
        sides = [(ring[i], ring[i + 1]) for i in range(4)]
        long = max(float(np.hypot(*(b1 - a1))) for a1, b1 in sides)
        # Of the longer sides (both pairs, where it's nearly square) the one whose middle is nearest the road.
        a, z = min((s for s in sides if np.hypot(*(s[1] - s[0])) >= 0.9 * long),
                   key=lambda s: route.distance(shapely.Point((s[0] + s[1]) / 2)))
        depth = box.area / float(np.hypot(*(z - a)))
        if depth < MIN_SIDE_M:
            continue
        at, _ = ctx.station(*((a + z) / 2))
        out.append({"item": ITEM, "way": b["id"], "front": [np.round(a, 3).tolist(), np.round(z, 3).tolist()],
                    "depth_m": round(depth, 2), "rows": int(np.clip((depth + 0.01) // ROW_M, 1, ROWS_MAX)),
                    "roof": _covered(b, venue), "at_m": round(at, 1),
                    "source": "OpenStreetMap", "licence": "ODbL", "estimated": True})
    return out


def _frame(r: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """The front's first end, the way along it, the way back from the track, and its length. The ring ran anticlockwise,
    so the stand is on the left of its front."""
    a, z = np.asarray(r["front"], dtype=float)
    length = float(np.hypot(*(z - a)))
    way = (z - a) / length
    return a, way, np.array([-way[1], way[0]]), length


def floor(r: dict, ctx: Context) -> float | None:
    """The height its first row is measured from: the highest ground along the front."""
    a, way, _, length = _frame(r)
    p = a + np.linspace(0, length, 9)[:, None] * way
    h = np.asarray(ctx.ground(p[:, 0], p[:, 1]), dtype=float)
    return float(np.nanmax(h)) if np.isfinite(h).any() else None


def places(r: dict, ctx: Context, apart_m: float) -> np.ndarray:
    """(n, 3): where people may stand, every `apart_m` along every row."""
    a, way, back, length = _frame(r)
    base = floor(r, ctx)
    along = np.arange(0.6, length - 0.5, apart_m)
    if base is None or not len(along):
        return np.zeros((0, 3))
    rows = [np.column_stack([a + way * along[:, None] + back * ROW_M * (k + 0.3),
                             np.full(len(along), base + FRONT_M + k * RISE_M)]) for k in range(r["rows"])]
    return np.vstack(rows)


def build(records: list[dict], ctx: Context) -> Built:
    parts, solid, zones, kept = {FRAME: _Builder(), BENCH: _Builder()}, _Builder(), [], []
    for r in records:
        base = floor(r, ctx)
        if base is None:
            continue
        kept.append(r)
        a, way, back, length = _frame(r)
        deep = r["rows"] * ROW_M

        def ac(s, d, h, a=a, way=way, back=back):
            return ctx.frame.to_ac(*(a + way * s + back * d), h)

        def turned(v):
            return np.array([v[0], 0.0, -v[1]])

        corners = [(0, 0), (length, 0), (length, deep), (0, deep)]
        zones.append(shapely.Polygon([a, a + way * length, a + way * length + back * max(deep, r["depth_m"]),
                                      a + back * max(deep, r["depth_m"])]))
        ground = np.asarray(ctx.ground(*np.array(zones[-1].exterior.coords).T), dtype=float)
        foot = min(float(np.nanmin(ground)) if np.isfinite(ground).any() else base, base) - SINK_M
        wide = max(length / 4.0, 1.0)
        up = np.array([0.0, 1.0, 0.0])
        for k in range(r["rows"]):
            z0 = foot if k == 0 else base + FRONT_M + (k - 1) * RISE_M
            z1, d0, d1 = base + FRONT_M + k * RISE_M, k * ROW_M, (k + 1) * ROW_M
            parts[FRAME].quad(ac(0, d0, z0), ac(length, d0, z0), ac(length, d0, z1), ac(0, d0, z1), turned(-back),
                              [(0, 1), (wide, 1), (wide, 0.8), (0, 0.8)])
            parts[BENCH].quad(ac(0, d0, z1), ac(length, d0, z1), ac(length, d1, z1), ac(0, d1, z1), up,
                              [(0, 0), (wide, 0), (wide, 0.25), (0, 0.25)])
            for s, n in ((0.0, -way), (length, way)):  # the ends, a strip a row
                parts[FRAME].quad(ac(s, d0, foot), ac(s, d1, foot), ac(s, d1, z1), ac(s, d0, z1), turned(n),
                                  [(0, 1), (0.2, 1), (0.2, 0), (0, 0)])
        top = base + FRONT_M + (r["rows"] - 1) * RISE_M
        rail = top + 1.0  # the back wall, up to a rail behind the last row
        for low, n in ((foot, back), (top, -back)):
            parts[FRAME].quad(ac(0, deep, low), ac(length, deep, low), ac(length, deep, rail), ac(0, deep, rail),
                              turned(n), [(0, 1), (wide, 1), (wide, 0), (0, 0)])
        if r["roof"]:
            z0, z1 = top + ROOF_M, top + ROOF_M + ROOF_THICK_M
            uv = [(0, 0), (wide, 0), (wide, 1), (0, 1)]
            parts[FRAME].quad(*(ac(s, d, z1) for s, d in corners), up, uv)
            parts[FRAME].quad(*(ac(s, d, z0) for s, d in corners), -up, uv)
            for (s0, d0), (s1, d1), n in zip(corners, corners[1:] + corners[:1], (-back, way, back, -way)):
                parts[FRAME].quad(ac(s0, d0, z0), ac(s1, d1, z0), ac(s1, d1, z1), ac(s0, d0, z1), turned(n),
                                  [(0, 0.1), (1, 0.1), (1, 0), (0, 0)])
            for s in np.linspace(0.1, length - 0.1, max(int(length / POST_EVERY_M), 1) + 1):
                for side, n in ((-0.06, -way), (0.06, way)):
                    parts[FRAME].quad(ac(s + side, deep - 0.12, top), ac(s + side, deep, top), ac(s + side, deep, z0),
                                      ac(s + side, deep - 0.12, z0), turned(n), [(0, 1), (0.05, 1), (0.05, 0), (0, 0)])
        for p, q, n in zip(corners, corners[1:] + corners[:1], (-back, way, back, -way)):
            solid.quad(ac(*p, foot), ac(*q, foot), ac(*q, base + COLLIDER_M), ac(*p, base + COLLIDER_M), turned(n),
                       [(0, 1), (1, 1), (1, 0), (0, 0)])
    if not kept:
        return Built()
    meshes = [b.mesh(f"STAND_{m.removeprefix('stand_').upper()}", m) for m, b in parts.items() if b.count]
    meshes.append(solid.mesh("1WALL_STANDS", FRAME, renderable=False))
    return Built(meshes, {m: Material(m, m, properties=dict(PROPERTIES)) for m in parts},
                 {FRAME: facades.plain((150, 153, 156), 71), BENCH: facades.plain((176, 170, 158), 73)},
                 kept, shapely.union_all(zones))
