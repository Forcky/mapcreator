"""Gravel traps and sealed run-off: the ground a car leaves a race track onto (docs/race-tracks.md, "Gravel traps").

**Where.** A trap is an outline, never a guess: OpenStreetMap's sand and gravel areas within TRAP_REACH_M of the route,
and the venue's own `gravel_traps` facts, each traced from imagery that allows it. A track with neither has none, and
its run-off is the verge and the ground as anywhere: of Baskerville's bends, one has a trap.

**Trimmed.** A mapper often draws a trap to the wall behind it, or across it. The part behind a barrier (seen from the
road) goes, and the rest stops BARRIER_GAP_M short of it. A verge of VERGE_M stays between the trap and the tarmac,
the least that FIA's Appendix O gives, except along a sealed run-off, which a trap may touch.

**Sealed run-off** is the venue's `sealed_run_off` facts: an outline, or `to_area`, the OSM trap that the tarmac runs
out to, which fills the ground between that trap and the road and is always an estimate.

**Height.** The drawn gravel lies TOP_DROP_M below the ground around it (FIM's 2024 circuit standard: 1-2 cm below the
edge). Assetto Corsa's wheels stand on a surface and never sink into it, so the driven surface is a second, unseen one,
SINK_M deeper: the wheels look sunk in. Both start level with the ground at the outline, so there's no step to hit, and
ramp down over TOP_RAMP_M and SINK_RAMP_M.

A sealed run-off and its trap are graded as one surface (`graded`): from the road's edge, at the road's own slope across,
it climbs no steeper than CLIMB, and rounds off into the ground where that's lower. The ground as built won't do. It
falls away as a verge beside the road and climbs back, and at Symmons Plains' hairpin it then climbs 1.1 m in 9 m to a
sharp crest, which threw a car into the air at 55 km/h.

The surfaces, SAND and RUNOFF, are in `core.package`.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import shapely
from PIL import Image

from mapcreator.core import race
from mapcreator.core.scene import Material
from mapcreator.core.textures import asphalt, tileable_noise

TRAP_KEY, SEALED_KEY = "SAND", "RUNOFF"
TRAP_MATERIAL, SEALED_MATERIAL = "gravel_trap", "run_off"

TRAP_REACH_M = 30.0  # from the route's centreline (estimate: Symmons Plains' furthest is 21 m)
TRAP_MIN_M2 = 50.0  # smaller is a bunker, a heap or a sliver left by the trimming
VERGE_M = 1.0  # FIA Appendix O (2025), 7.6: verges are usually 1 m to 5 m wide
BARRIER_GAP_M = 1.0
LINK_HALF_M = 4.0  # half the width of a pit lane or link road that neither OSM nor the venue gives one (estimate)
CORNER_M = 5.0  # an outline's corners are curved from this far before to this far after (estimate)
CLIMB = 0.10  # the steepest a run-off should rise from the road (FIM's circuit standard, 2024)
CLIMB_EASE_M = 6.0  # it takes this far to get from the road's own slope across to CLIMB (estimate)
CREST_M = 0.4  # the climb and the ground are rounded together where they're closer than this in height (estimate)
SEALED_JOIN_M = 10.0  # how far a sealed run-off with no trap behind it takes to come to the ground's height (estimate)
SEALED_REACH_M = 6.0  # how much further than a trap's nearest point its sealed run-off meets it (estimate)

TOP_DROP_M, TOP_RAMP_M = 0.02, 0.5
SINK_M, SINK_RAMP_M = 0.08, 3.0  # estimates, to be judged in game

TRAP_TILE_M = 8.0  # metres to one repeat of its texture
SEALED_PROPERTIES = {"ksAmbient": 0.35, "ksDiffuse": 0.42, "ksSpecular": 0.06, "ksSpecularEXP": 28.0}  # the road's


def is_trap(tags: dict) -> bool:
    """Whether an OSM area is loose ground of the kind traps are made of."""
    if any(k in tags for k in ("highway", "area:highway", "amenity", "building", "parking")):
        return False
    return (tags.get("natural") in ("sand", "shingle")
            or tags.get("surface") in ("sand", "gravel", "fine_gravel", "pebblestone"))


def _polygons(g: shapely.Geometry) -> list[shapely.Polygon]:
    return [p for p in shapely.get_parts(g) if p.geom_type == "Polygon"]


def _polygon(xy) -> shapely.Polygon | None:
    """The outline as one valid polygon, or None. A mapper's figure of eight keeps its largest part."""
    if xy is None or len(xy) < 3:
        return None
    return max(_polygons(shapely.make_valid(shapely.Polygon(xy))), key=lambda p: p.area, default=None)


def _rounded(p: shapely.Polygon | None) -> shapely.Polygon | None:
    """The outline with every corner curved, inward and outward ones alike: mapped points are joined by straight lines,
    which look cut with a ruler from the track. A curve takes at most half of each side it joins."""
    if p is None:
        return None
    at = np.asarray(p.simplify(0.3).exterior.coords)[:-1]
    before, after = np.roll(at, 1, axis=0) - at, np.roll(at, -1, axis=0) - at

    def end(way):
        length = np.hypot(*way.T)
        return at + way * (np.minimum(CORNER_M, length / 2) / length)[:, None]

    u = np.linspace(0.0, 1.0, 9)[None, :, None]
    curves = (1 - u) ** 2 * end(before)[:, None] + 2 * u * (1 - u) * at[:, None] + u**2 * end(after)[:, None]
    return _polygon(curves.reshape(-1, 2))


def _lines(items: list[dict]) -> list[shapely.LineString]:
    return [shapely.LineString(b["xy"]) for b in items if len(b.get("xy", ())) >= 2]


def _listed(fact) -> list[dict]:
    return [] if fact is None else fact if isinstance(fact, list) else [fact]


def _in_front(p: shapely.Polygon, walls: shapely.Geometry, road: shapely.Geometry) -> bool:
    """Whether a piece of a trap is on the road's side of the barriers: nothing between its middle and the road."""
    middle = p.representative_point()
    return not shapely.shortest_line(middle, road).intersects(walls)


def _sources(venue: race.Venue, route: shapely.LineString) -> list[dict]:
    """The traps as mapped: {"id", "outline", "osm" or None, "source", "licence", "estimated"}."""
    found = []
    for a in venue.areas:
        p = _rounded(_polygon(a["xy"])) if is_trap(a["tags"]) else None
        if p is not None and p.distance(route) <= TRAP_REACH_M:
            found.append({"id": f"trap_w{a['id']}", "outline": p, "osm": a["id"], "source": "OpenStreetMap",
                          "licence": "ODbL", "estimated": False})
    for i, f in enumerate(_listed(venue.facts.get("gravel_traps")), 1):
        p = _rounded(_polygon(f["xy"]))
        if p is not None:
            found.append({"id": f"trap_{i}", "outline": p, "osm": None, "source": f["source"],
                          "licence": f["licence"], "estimated": bool(f.get("estimated"))})
    return found


def _sealed_to(trap: shapely.Polygon, tarmac: shapely.Geometry) -> shapely.Geometry:
    """The ground between a trap and the road where they're nearest."""
    reach = trap.distance(tarmac) + SEALED_REACH_M
    return shapely.union_all([trap.intersection(tarmac.buffer(reach)),
                              tarmac.intersection(trap.buffer(reach))]).convex_hull


def outlines(venue: race.Venue, ctx: race.Context) -> list[dict]:
    """Every trap and sealed run-off as built: {"id", "kind", "polygon", "osm", "source", "licence", "estimated"}."""
    route = shapely.LineString(ctx.xy)
    traps = _sources(venue, route)
    walls = shapely.union_all(_lines(venue.barriers) + _lines(_listed(venue.facts.get("barriers"))))
    widths = {f["way"]: f["width_m"] for f in _listed(venue.facts.get("layouts")) if "width_m" in f}
    lanes = [shapely.LineString(w["xy"]).buffer(_half_width(w, widths) + VERGE_M, cap_style="flat")
             for w in venue.ways if w["role"] in ("pit_lane", "link") and len(w["xy"]) >= 2]

    sealed = []
    for i, f in enumerate(_listed(venue.facts.get("sealed_run_off")), 1):
        to = next((t["outline"] for t in traps if t["osm"] == f["to_area"]), None) if "to_area" in f else None
        shape = _sealed_to(to, ctx.tarmac) if to is not None else _polygon(f.get("xy"))
        if shape is not None:
            shape = shape.difference(shapely.union_all([ctx.tarmac] + [t["outline"] for t in traps]))
            sealed.append({"id": f"sealed_{i}", "kind": "sealed_run_off", "shape": shape, "osm": f.get("to_area"),
                           "source": f["source"], "licence": f["licence"],
                           "estimated": bool(f.get("estimated")) or "to_area" in f})
    paved = shapely.union_all([s["shape"] for s in sealed])
    # The verge isn't kept where a sealed run-off lies between the road and the trap.
    keep_off = shapely.union_all([ctx.tarmac.buffer(VERGE_M).difference(paved.buffer(VERGE_M)), ctx.tarmac] + lanes)

    out, taken = [], shapely.union_all([paved])
    for t in traps:
        shape = t["outline"].difference(shapely.union_all([keep_off, taken, walls.buffer(BARRIER_GAP_M)]))
        pieces = [p for p in _polygons(shape) if p.area >= TRAP_MIN_M2 and _in_front(p, walls, route)]
        taken = shapely.union_all([taken] + pieces)  # two sources of one trap don't build it twice
        out += _named(t, "gravel_trap", pieces)
    for s in sealed:
        out += _named(s, "sealed_run_off", [p for p in _polygons(s["shape"]) if p.area >= 1.0])
    return out


def _named(source: dict, kind: str, pieces: list[shapely.Polygon]) -> list[dict]:
    keep = {k: source[k] for k in ("osm", "source", "licence", "estimated")}
    return [{"id": source["id"] + (f"_p{i}" if i > 1 else ""), "kind": kind, "polygon": p, **keep}
            for i, p in enumerate(pieces, 1)]


def _half_width(way: dict, widths: dict[int, float]) -> float:
    if way["id"] in widths:
        return widths[way["id"]] / 2
    try:
        return max(float(way["tags"]["width"]) / 2, 1.0)
    except (KeyError, ValueError):
        return LINK_HALF_M


def sunk(ground: Callable, outline: shapely.Polygon, *drops: tuple[float, float]) -> Callable:
    """The ground's height, lowered inside the outline by each (depth, ramp): nothing at its edge, all of the depth
    `ramp` metres in."""
    edge = outline.boundary
    shapely.prepare(edge)

    def height(e, n):
        e, n = np.asarray(e, dtype=float), np.asarray(n, dtype=float)
        points = shapely.points(e, n)
        inside = np.where(shapely.covers(outline, points), shapely.distance(edge, points), 0.0)
        return ground(e, n) - sum(depth * np.clip(inside / ramp, 0.0, 1.0) for depth, ramp in drops)

    return height


def _climb(ctx: race.Context) -> Callable:
    """(e, n) -> (height, out, across): the highest a run-off may be there, how far it is outside the road's edge, and
    the unit vector (e, n) outwards. At the edge it has the road's own height and slope across, then bends to CLIMB."""
    route = shapely.LineString(ctx.xy)

    def climb(e, n):
        points = shapely.points(e, n)
        d = shapely.line_locate_point(route, points)

        def at(a):
            return np.interp(d, ctx.s, a)

        x, y, heading = at(ctx.xy[:, 0]), at(ctx.xy[:, 1]), at(np.unwrap(ctx.heading))
        left = -np.sin(heading) * (e - x) + np.cos(heading) * (n - y) > 0
        half = np.where(left, at(ctx.half_left), at(ctx.half_right))
        slope = -np.where(left, at(ctx.slope_left), at(ctx.slope_right))
        out = np.maximum(shapely.distance(route, points) - half, 0.0)
        bend = np.minimum(out, CLIMB_EASE_M)
        rise = slope * out + (CLIMB - slope) * (out - bend + bend**2 / (2 * CLIMB_EASE_M))
        side = np.where(left, 1.0, -1.0)
        return at(ctx.z) + half * slope + rise, out, (-np.sin(heading) * side, np.cos(heading) * side)

    return climb


def graded(ctx: race.Context) -> Callable:
    """The height of a trap with a sealed run-off before it: the ground's, but no more than `_climb`'s, with the crest
    between them rounded over CREST_M."""
    climb = _climb(ctx)

    def height(e, n):
        e, n = np.broadcast_arrays(np.asarray(e, dtype=float), np.asarray(n, dtype=float))
        ground, most = ctx.ground(e, n), climb(e, n)[0]
        near = np.maximum(CREST_M - np.abs(ground - most), 0.0)
        return np.minimum(ground, most) - near**2 / (4 * CREST_M)

    return height


def from_road(ctx: race.Context, traps: list[shapely.Polygon]) -> Callable:
    """A sealed run-off's height: `_climb`'s from the road's edge, coming evenly to the height of the nearest place on
    its trap (`graded`), or to the ground's SEALED_JOIN_M out."""
    climb = _climb(ctx)
    trap = shapely.union_all(traps)
    shapely.prepare(trap)

    def height(e, n):
        e, n = np.broadcast_arrays(np.asarray(e, dtype=float), np.asarray(n, dtype=float))
        most, out, across = climb(e, n)
        if traps:
            points = shapely.points(e, n)
            to = shapely.get_point(shapely.shortest_line(points, trap), 1)
            to_e, to_n, far = shapely.get_x(to), shapely.get_y(to), shapely.distance(points, trap)
            end = graded(ctx)(to_e, to_n)
        else:
            far = np.maximum(SEALED_JOIN_M - out, 0.0)
            to_e, to_n = e + across[0] * far, n + across[1] * far
            end = ctx.ground(to_e, to_n)
        return most + (end - climb(to_e, to_n)[0]) * out / np.maximum(out + far, 1e-6)

    return height


def patches(venue: race.Venue, ctx: race.Context) -> list[race.Patch]:
    found, built = [], outlines(venue, ctx)
    sealed = {o["osm"] for o in built if o["kind"] == "sealed_run_off" and o["osm"] is not None}
    for o in built:
        p = o["polygon"]
        if o["kind"] == "gravel_trap":
            ground = graded(ctx) if o["osm"] in sealed else ctx.ground
            top = (TOP_DROP_M, TOP_RAMP_M)
            found.append(race.Patch(o["id"], p, sunk(ground, p, top), TRAP_KEY, TRAP_MATERIAL,
                                    drive_height=sunk(ground, p, top, (SINK_M, SINK_RAMP_M)),
                                    repeat_m=TRAP_TILE_M))
        else:
            to = [t["polygon"] for t in built if t["kind"] == "gravel_trap" and o["osm"] is not None
                  and t["osm"] == o["osm"]]
            found.append(race.Patch(o["id"], p, from_road(ctx, to), SEALED_KEY, SEALED_MATERIAL))
    return found


def plan(venue: race.Venue, ctx: race.Context) -> list[dict]:
    """What was cut, and where, from the patches themselves (`ctx.patches`): by now the tarmac takes in the sealed
    run-off, so working the outlines out again would trim them twice. `at_m` and `side` are the outline's middle seen
    from the route."""
    traps = {t["id"]: t for t in _sources(venue, shapely.LineString(ctx.xy))}
    sealed = {f"sealed_{i}": f for i, f in enumerate(_listed(venue.facts.get("sealed_run_off")), 1)}
    records = []
    for patch in ctx.patches:
        name, p = patch.id.split("_p")[0], patch.outline
        if name in traps:
            t = traps[name]
            about = {"kind": "gravel_trap", **{k: t[k] for k in ("osm", "source", "licence", "estimated")}}
        elif name in sealed:
            f = sealed[name]
            about = {"kind": "sealed_run_off", "osm": f.get("to_area"), "source": f["source"],
                     "licence": f["licence"], "estimated": bool(f.get("estimated")) or "to_area" in f}
        else:
            continue
        at, left = ctx.station(p.centroid.x, p.centroid.y)
        records.append({"id": patch.id, **about, "area_m2": round(p.area, 1), "at_m": round(at, 1),
                        "side": "L" if left > 0 else "R",
                        "xy": [[round(x, 2), round(y, 2)] for x, y in p.exterior.coords],
                        "holes": [[[round(x, 2), round(y, 2)] for x, y in r.coords] for r in p.interiors]})
    return records


def build(records: list[dict], ctx: race.Context) -> race.Built:
    """The patches' look. Their meshes are the mesh stage's, cut from `patches`."""
    if not records:
        return race.Built()
    # Rounded to a centimetre, a thin end can fold over itself.
    shapes = shapely.make_valid([shapely.Polygon(r["xy"], r["holes"]) for r in records])
    built = race.Built(records=records, zones=shapely.union_all(shapes))
    kinds = {r["kind"] for r in records}
    if "gravel_trap" in kinds:
        built.materials[TRAP_MATERIAL] = Material(TRAP_MATERIAL, TRAP_MATERIAL)
        built.textures[TRAP_MATERIAL] = gravel_trap()
    if "sealed_run_off" in kinds:
        built.materials[SEALED_MATERIAL] = Material(SEALED_MATERIAL, SEALED_MATERIAL, properties=SEALED_PROPERTIES)
        built.textures[SEALED_MATERIAL] = asphalt()
    return built


def gravel_trap(size: int = 1024, seed: int = 301) -> Image.Image:
    """Washed, rounded gravel from above, one tile TRAP_TILE_M wide: pale stones of a pixel or two (8-20 mm, FIM's
    range), darker gaps between them, and the faint furrows a rake leaves, 0.5 m apart. Periodic both ways."""
    grain = tileable_noise(size, 0.3, seed)
    broad = tileable_noise(size, 2.0, seed + 1)
    at = np.arange(size) / size
    wander = 0.12 * (tileable_noise(size, 2.6, seed + 2) - 0.5)
    furrow = np.cos(2 * np.pi * (TRAP_TILE_M / 0.5) * (at[None, :] + wander / TRAP_TILE_M))
    light = 1 + 0.30 * (grain - 0.5) + 0.10 * (broad - 0.5) + 0.035 * furrow
    rgb = np.array([190.0, 176.0, 150.0]) * light[..., None]
    gaps = np.quantile(grain, 0.06)
    rgb = np.where((grain < gaps)[..., None], rgb * 0.72, rgb)
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
