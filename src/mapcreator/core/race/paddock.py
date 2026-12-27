"""A race track's paddock and access roads: the sealed and gravel ground behind the pits, and the service roads to it.

**Where.** OpenStreetMap's service roads near the track, and its paved areas (`area=yes`), except those that are the pit
lane's. Nothing is made up: a track with none mapped has none. The venue's facts add to that or put it right:

- `paved_areas`: [{"outline", "surface"}], ground traced where OSM has only a line through it.
- `access_roads`: [{"way", "width_m", "surface"}] says how an OSM road is, or [{"line", "width_m", "surface"}] adds one.

- `other_roads`: {"width_m"} says the raceways beside the lap that no layout drives are still there: another circuit's
  road, a kart track's short cuts. They're sealed, and this wide, unless OpenStreetMap says otherwise.

**What of.** The facts' surface, else OSM's. A road with neither takes that of a mapped one it touches, else gravel; its
width is OSM's `width`, else 3 m a lane, else WIDTH_M. Those are estimates, and the record says so.

**How.** Each is a patch cut into the ground at the ground's own height, evened out over GRADE_M as a made surface is:
the ground's own bumps threw a car at 43 km/h in game. All of them share that one surface, so none steps where two
meet. They're planned before every other item's, so the pit lane, another layout's road and the traps keep their shapes
and take their ground from them. Beside one of those roads they come to that road's height over EASE_M. Buildings stand
on the ground left inside them.

**Surfaces.** PADDOCK is the road's grip and ACCESS is gravel's (`core.package`). Neither is valid track, so cutting
through the paddock counts as leaving it. They aren't among `Context.tarmac`, which is what's raced on.
"""

from __future__ import annotations

import numpy as np
import shapely
import shapely.ops
from PIL import Image

from mapcreator.core import race, textures
from mapcreator.core.scene import Material

SEALED_KEY, LOOSE_KEY = "PADDOCK", "ACCESS"
SEAL, CONCRETE, GRAVEL, GRAVEL_ROAD, DIRT_ROAD = ("paddock_seal", "paddock_concrete", "paddock_gravel",
                                                  "paddock_gravel_road", "paddock_dirt_road")

SURFACES = {  # OSM's `surface` and the facts': what each is built as; any other (grass, say) isn't built
    **dict.fromkeys(("asphalt", "paved", "chipseal", "sett", "paving_stones"), "asphalt"),
    **dict.fromkeys(("concrete", "concrete:plates", "concrete:lanes"), "concrete"),
    **dict.fromkeys(("unpaved", "compacted", "gravel", "fine_gravel", "pebblestone"), "gravel"),
    **dict.fromkeys(("dirt", "ground", "earth", "mud"), "dirt")}
SEALED = ("asphalt", "concrete")
UNKNOWN = "gravel"

LANE_M = 3.0  # a lane of a road mapped with `lanes` (estimate)
WIDTH_M = 4.5  # a road with neither width nor lanes (estimate)
TOUCH_M = 1.0  # a road this near a mapped one meets it
EASE_M = 6.0
GRADE_M = 4.0  # the standard deviation the ground is averaged over: a wave 12 m long keeps about a tenth of its height
OWN_M = 2.0  # a raceway this near the lap's middle is the lap: smoothing moves it a metre or so off OSM's line
MIN_M2 = 4.0  # scraps smaller than this are left as ground
CURVE_M = 3.0  # a mapped road's corners are rounded over this much
FLAT_REPEAT_M = 4.0
RACEWAY = "raceway_w"  # how the ids of `_other_roads` start, with OSM's way after it


def _surface(tags: dict) -> str | None:
    """What a road is made of: one of SURFACES' values, "" for one that isn't built, None where nothing says."""
    s = tags.get("surface")
    return None if s is None else SURFACES.get(str(s).lower(), "")


def _width(tags: dict) -> tuple[float, bool]:
    """(metres, whether it's an estimate)."""
    try:
        return float(np.clip(float(tags["width"]), 2.0, 20.0)), False
    except (KeyError, ValueError):
        pass
    try:
        return float(np.clip(LANE_M * float(tags["lanes"]), LANE_M, 20.0)), True
    except (KeyError, ValueError):
        return WIDTH_M, True


def _smooth(xy: np.ndarray) -> shapely.LineString:
    """A road's line with its corners rounded, so its edges and texture don't fold."""
    line = shapely.LineString(xy).simplify(0.1)
    p = np.asarray(line.coords)
    if len(p) < 3:
        return line
    out = [p[:1]]
    u = np.linspace(0.0, 1.0, 7)[:, None]
    for a, b, c in zip(p, p[1:], p[2:]):
        la, lc = np.hypot(*(a - b)), np.hypot(*(c - b))
        start, end = b + (a - b) * min(CURVE_M / la, 0.45), b + (c - b) * min(CURVE_M / lc, 0.45)
        out.append((1 - u) ** 2 * start + 2 * u * (1 - u) * b + u ** 2 * end)
    return shapely.LineString(np.vstack([*out, p[-1:]]))


def _polygons(g: shapely.Geometry) -> list[shapely.Polygon]:
    return [p for p in shapely.get_parts(g) if p.geom_type == "Polygon" and p.area >= MIN_M2]


def _listed(fact) -> list[dict]:
    return [] if fact is None else fact if isinstance(fact, list) else [fact]


def _other_roads(venue: race.Venue, ctx: race.Context) -> list[dict]:
    """The raceways near the lap that no layout of it drives, where the venue's facts have them (`other_roads`), as
    `ground` has a road: the pieces of each that leave the lap's tarmac, from its middle on. What of them is under that,
    or a layout's, isn't cut there."""
    from mapcreator.core.race import layouts, pit_lane

    fact = venue.facts.get("other_roads")
    if not fact:
        return []
    lap, half = shapely.LineString(ctx.xy), float(np.maximum(ctx.half_left, ctx.half_right).max())
    own = lap.buffer(OWN_M)
    used = {w.swap.way for w in layouts.walks(venue, ctx) if w.swap is not None}
    used |= {i for w in venue.role("link") if w["id"] in used for i in w.get("pieces", ())}
    if pit_lane.lane(venue, ctx) is not None:
        used |= {w["id"] for w in venue.role("pit_lane")}
    out = []
    for w in venue.ways:
        tags = w["tags"]
        if (w["role"] == "service" or "pieces" in w or w["id"] in used or tags.get("highway") != "raceway"
                or tags.get("area") == "yes" or pit_lane.closed(tags) or len(w["xy"]) < 2):
            continue
        width, guess = _width(tags)
        off = shapely.get_parts(shapely.line_merge(_smooth(np.asarray(w["xy"], dtype=float)).difference(own)))
        off = [g for g in off if shapely.distance(lap, shapely.points(shapely.get_coordinates(g))).max(initial=0) > half]
        for k, line in enumerate(off):
            out.append({"id": f"{RACEWAY}{w['id']}" + (f"_{k + 1}" if k else ""), "kind": "road", "line": line,
                        "width_m": width if "width" in tags else float(fact["width_m"]),
                        "surface": _surface(tags) if "surface" in tags else "asphalt", "source": "OpenStreetMap",
                        "licence": "ODbL", "estimated": guess or "surface" not in tags})
    return out


def raceways(ctx: race.Context) -> list[shapely.Polygon]:
    """The ground of `_other_roads` as cut: a car can drive there, so nothing we make up may stand on it."""
    return [p.outline for p in ctx.patches if p.id.startswith(RACEWAY)]


def mouths(venue: race.Venue, ctx: race.Context) -> list[tuple[str, float, float]]:
    """Where a sealed one of `_other_roads` opens off the lap's edge, as `core.race.layouts.mouths` gives a link's."""
    from mapcreator.core.race import layouts

    roads = [r["line"].buffer(r["width_m"] / 2, cap_style="flat") for r in _other_roads(venue, ctx)
             if r["surface"] in SEALED]
    return layouts.opened(shapely.union_all(roads), ctx) if roads else []


def ground(venue: race.Venue, ctx: race.Context | None = None) -> list[dict]:
    """Everything mapped, before anything is taken off it: {"id", "kind" ("road" or "area"), "shape", "surface",
    "source", "licence", "estimated"}, a road with its `line` and `width_m`. In the order it's laid, roads first. With
    `ctx`, the lap as built, the raceways beside it are among them (`_other_roads`)."""
    osm = {"source": "OpenStreetMap", "licence": "ODbL"}
    said = {f["way"]: f for f in _listed(venue.facts.get("access_roads")) if "way" in f}
    roads, areas = [], []
    for w in venue.role("service"):
        xy, tags = np.asarray(w["xy"], dtype=float), w["tags"]
        if len(xy) < 2:
            continue
        if tags.get("area") == "yes" and len(xy) > 3:
            shape = shapely.make_valid(shapely.Polygon(xy))
            areas.append({"id": f"paddock_w{w['id']}", "kind": "area", "shape": shape, "surface": _surface(tags),
                          **osm, "estimated": False})
            continue
        fact = said.get(w["id"], {})
        width, guess = (fact["width_m"], False) if "width_m" in fact else _width(tags)
        line = _smooth(xy)
        roads.append({"id": f"access_w{w['id']}", "kind": "road", "line": line, "width_m": width,
                      "surface": _surface(fact) if "surface" in fact else _surface(tags),
                      **({k: fact[k] for k in ("source", "licence")} if fact else osm),
                      "estimated": guess or bool(fact.get("estimated"))})
    for i, f in enumerate((f for f in _listed(venue.facts.get("access_roads")) if "way" not in f), 1):
        roads.append({"id": f"access_{i}", "kind": "road", "line": _smooth(np.asarray(f["xy"], dtype=float)),
                      "width_m": f.get("width_m", WIDTH_M), "surface": _surface(f), "source": f["source"],
                      "licence": f["licence"], "estimated": bool(f.get("estimated")) or "width_m" not in f})
    for i, f in enumerate(_listed(venue.facts.get("paved_areas")), 1):
        areas.append({"id": f"paddock_{i}", "kind": "area", "surface": _surface(f), "source": f["source"],
                      "shape": shapely.make_valid(shapely.Polygon(f["xy"])), "licence": f["licence"],
                      "estimated": bool(f.get("estimated"))})
    if ctx is not None:
        roads += _other_roads(venue, ctx)
    for r in roads:
        r["shape"] = r["line"].buffer(r["width_m"] / 2, cap_style="flat")
    known = [x for x in roads + areas if x["surface"]]
    for x in roads + areas:
        if x["surface"] is None:
            by = [k for k in known if k["shape"].distance(x.get("line", x["shape"])) <= TOUCH_M]
            x["surface"], x["estimated"] = (by[0]["surface"] if by else UNKNOWN), True
    # Loose ground first: where a sealed road meets a gravel one, the seal runs on.
    kept = [x for x in roads + areas if x["surface"]]
    return sorted(kept, key=lambda x: (x["surface"] in SEALED, x["kind"] == "area"))


def _others(venue: race.Venue, ctx: race.Context) -> list[race.Patch]:
    """The roads later items cut (the pit lane, another layout's), whose heights the paddock meets."""
    out = []
    for name, item in race.items():
        if name in ("pit_lane", "layouts") and hasattr(item, "patches"):
            out += item.patches(venue, ctx)
    return out


def _graded(ground):
    """The ground averaged about each point (a Gaussian, GRADE_M). An even slope keeps its height."""
    a = np.arange(-2.0, 2.01, 0.5) * GRADE_M
    x, y = (g.ravel() for g in np.meshgrid(a, a))
    near = np.hypot(x, y) <= 2.0 * GRADE_M
    x, y = x[near], y[near]
    weight = np.exp(-(x ** 2 + y ** 2) / (2 * GRADE_M ** 2))

    def height(e, n):
        h = np.asarray(ground(e, n), dtype=float)
        total, shares = np.zeros(h.shape), np.zeros(h.shape)
        many = (-1,) + (1,) * h.ndim
        for g, w in zip(np.asarray(ground(e + x.reshape(many), n + y.reshape(many)), dtype=float), weight):
            known = np.isfinite(g)
            total += np.where(known, g, 0.0) * w
            shares += known * w
        # Beside the ground's edge the average leans to one side, so there it's the ground's own.
        return np.where(shares > 0.99 * weight.sum(), total / np.maximum(shares, 1e-9), h)

    return height


def _height(ctx: race.Context, others: list[race.Patch]):
    """The graded ground's height, coming to that of each road in `others` over the last EASE_M before it."""
    ground = _graded(ctx.ground)
    for p in others:
        shapely.prepare(p.outline)

    def height(e, n):
        e, n = np.broadcast_arrays(np.asarray(e, dtype=float), np.asarray(n, dtype=float))
        h = np.array(ground(e, n), dtype=float)
        points = shapely.points(e, n)
        for p in others:
            near = shapely.dwithin(p.outline, points, EASE_M)
            if not near.any():
                continue
            edge = shapely.get_coordinates(shapely.shortest_line(points[near], p.outline))[1::2]
            step = np.asarray(p.height(*edge.T), float) - ground(*edge.T)
            x = shapely.distance(p.outline, points[near]) / EASE_M
            h[near] += np.where(np.isfinite(step), step, 0.0) * (1 - x * x * (3 - 2 * x))
        return h

    return height


def patches(venue: race.Venue, ctx: race.Context) -> list[race.Patch]:
    found = ground(venue, ctx)
    if not found:
        return []
    height = _height(ctx, _others(venue, ctx))
    built = shapely.union_all([shapely.make_valid(shapely.Polygon(b["xy"]))
                               for b in venue.buildings if len(b["xy"]) > 3])
    out = []
    for x in found:
        seal = x["surface"] in SEALED
        for k, p in enumerate(_polygons(x["shape"].difference(built))):
            look = {}
            if x["kind"] == "road" and not seal:
                look = {"centreline": np.asarray(x["line"].coords), "half_width": x["width_m"] / 2,
                        "repeat_m": textures.GRAVEL_TILE_M}
                material = GRAVEL_ROAD if x["surface"] == "gravel" else DIRT_ROAD
            else:
                look = {"repeat_m": FLAT_REPEAT_M}
                material = {"asphalt": SEAL, "concrete": CONCRETE}.get(x["surface"], GRAVEL)
            out.append(race.Patch(x["id"] + (f"_p{k + 1}" if k else ""), p, height,
                                  SEALED_KEY if seal else LOOSE_KEY, material, **look))
    return out


def plan(venue: race.Venue, ctx: race.Context) -> list[dict]:
    """A record for each patch that was cut."""
    by = {x["id"]: x for x in ground(venue, ctx)}
    out = []
    for p in ctx.patches:
        x = by.get(p.id.split("_p")[0])
        if x is not None:
            out.append({"id": p.id, **{k: x[k] for k in ("kind", "surface", "source", "licence", "estimated")},
                        "area_m2": round(p.outline.area, 1),
                        **({"width_m": round(x["width_m"], 1), "length_m": round(x["line"].length, 1)}
                           if x["kind"] == "road" else {})})
    return out


def build(records: list[dict], ctx: race.Context) -> race.Built:
    """The patches' look. Their meshes are the mesh stage's, cut from `patches`; they take no zone, so a barrier, a
    marshal's hut or a footbridge's stairs may stand on them."""
    from mapcreator.core import facades

    sealed = {"ksAmbient": 0.35, "ksDiffuse": 0.42, "ksSpecular": 0.05, "ksSpecularEXP": 20.0}
    loose = {"ksAmbient": 0.36, "ksDiffuse": 0.44, "ksSpecular": 0.02, "ksSpecularEXP": 15.0}
    looks = {SEAL: (lambda: textures.asphalt(seed=311), sealed),
             CONCRETE: (lambda: facades.plain((172, 170, 164), 61), sealed),
             GRAVEL: (yard, loose), GRAVEL_ROAD: (textures.gravel_road_narrow, loose),
             DIRT_ROAD: (textures.dirt_road_narrow, loose)}
    used = {p.material for p in ctx.patches} & looks.keys()
    return race.Built(records=records, materials={m: Material(m, m, properties=dict(looks[m][1])) for m in used},
                      textures={m: looks[m][0]() for m in used})


def yard(size: int = 512, seed: int = 313) -> Image.Image:
    """Rolled gravel with no wheel paths, for a yard: the gravel road's greys and browns. Periodic both ways."""
    broad, grain = textures.tileable_noise(size, 1.4, seed), textures.tileable_noise(size, 0.2, seed + 1)
    warm = textures.tileable_noise(size, 2.0, seed + 2)[..., None]
    base = np.array([146.0, 140.0, 132.0]) * (1 - warm) + np.array([150.0, 134.0, 112.0]) * warm
    light = 1 + 0.22 * (broad - 0.5) + 0.34 * (grain - 0.5)
    return Image.fromarray(np.clip(base * light[..., None], 0, 255).astype(np.uint8))
