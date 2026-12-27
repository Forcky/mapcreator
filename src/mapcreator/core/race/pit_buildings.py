"""The buildings of a race track's pits: garages with a roller door a bay, and the control tower.

Only mapped buildings are built: OSM's footprints, told apart by name ("Pit Garages") or by the facts' `pit_buildings`
([{"way", "kind": "garages" or "tower", "storeys"}], with an `outline` where OpenStreetMap hasn't got the building). Their
storeys come from the facts, else OSM's `building:levels`, else an estimate, which is two at least where a mapped
footbridge over the track runs into the building. An OSM `building:part` over one of them, with more levels, is the
storeys above it.

A footprint built here is this item's zone, so the track's ordinary buildings leave it out.
"""

from __future__ import annotations

import math

import numpy as np
import shapely
import shapely.geometry
import shapely.ops
from PIL import Image

from mapcreator.core import facades
from mapcreator.core.buildings import COLLIDER_M, _Builder, _flat
from mapcreator.core.race import Built, Context, Venue
from mapcreator.core.scene import Material

ITEM = "pit_buildings"
BAY_M = 6.0  # a garage's width along the lane (estimate; FIM 2024, 14.1, asks 7 m with a 6 m door for new ones)
STOREY_M = {"garages": 3.6, "tower": 3.0}
STOREYS = {"garages": 1, "tower": 2}  # estimates, with nothing mapped
PARAPET_M = 0.5
SINK_M = 0.6
REACH_M = 60.0  # a pit building stands this near the pit lane
DOOR_REACH_M = 30.0  # doors are on walls facing the lane, no further from it than this
FACING = math.cos(math.radians(40.0))

DOORS, PANEL, GLASS, ROOF = "pit_doors", "pit_panel", "pit_glass", "pit_roof"


def _kind(b: dict, facts: dict[int, dict]) -> str | None:
    if b["id"] in facts:
        return facts[b["id"]]["kind"]
    name = b["tags"].get("name", "").lower()
    if "garage" in name and "pit" in name:
        return "garages"
    return "tower" if "control tower" in name or "race control" in name else None


def _levels(tags: dict) -> int | None:
    try:
        return max(int(float(tags["building:levels"])), 1)
    except (KeyError, ValueError):
        return None


def _polygon(xy) -> shapely.Polygon:
    p = shapely.make_valid(shapely.Polygon(np.asarray(xy, dtype=float)))
    return max((g for g in shapely.get_parts(p) if g.geom_type == "Polygon"), key=lambda g: g.area)


def _bridge_ends(venue: Venue) -> list[shapely.Point]:
    """Both ends of each mapped footbridge over the track."""
    ways = [(cr.get("structure") or {}).get("deck") for cr in venue.facts.get("paths_over") or []
            if cr.get("kind") == "path" and cr.get("relation") == "over"]
    return [shapely.Point(way[k]) for way in ways if way for k in (0, -1)]


def plan(venue: Venue, ctx: Context) -> list[dict]:
    lane = next((r for r in ctx.records.get("pit_lane", []) if r["item"] == "lane"), None)
    if lane is None:
        return []
    drive = shapely.LineString(lane["xy"])
    facts = {f["way"]: f for f in venue.facts.get("pit_buildings") or []}
    footprints = [b for b in venue.buildings if len(b["xy"]) > 3]
    bridge_ends = _bridge_ends(venue)
    records = []
    for b in footprints:
        kind = _kind(b, facts)
        if kind is None or "building:part" in b["tags"]:
            continue
        poly = _polygon(b["xy"])
        if poly.distance(drive) > REACH_M:
            continue
        given = facts.get(b["id"], {}).get("storeys") or _levels(b["tags"])
        storeys = given or max(STOREYS[kind], 2 * any(poly.contains(p) for p in bridge_ends))
        xy = np.round(shapely.get_coordinates(poly.exterior), 3).tolist()
        records.append({"item": kind, "way": b["id"], "xy": xy, "from_storey": 0, "storeys": storeys,
                        "estimated": ["bays"] * (kind == "garages") + ["storeys"] * (not given)})
        for part in footprints:
            levels = _levels(part["tags"])
            if "building:part" not in part["tags"] or not levels or levels <= storeys:
                continue
            top = _polygon(part["xy"])
            if top.intersection(poly).area > 0.5 * top.area:
                records.append({"item": "upper", "of": kind, "way": part["id"], "from_storey": storeys,
                                "xy": np.round(shapely.get_coordinates(top.exterior), 3).tolist(),
                                "storeys": levels, "estimated": []})
    return records


# -- textures ----------------------------------------------------------------------------------------------------------

def doors() -> Image.Image:
    """One garage bay: a concrete frame round a roller door, `BAY_M` by one storey."""
    size, storey = facades.SIZE, STOREY_M["garages"]
    img = facades._canvas((186, 184, 178), 0.04, 71)
    side, head = facades._px(0.45, BAY_M), facades._px(0.6, storey)
    facades._rect(img, side, head, size - side, size, (206, 208, 208))
    slat = max(facades._px(0.12, storey), 4)
    for y in range(head, size, slat):
        facades._rect(img, side, y, size - side, y + max(slat // 4, 1), (168, 171, 172))
    facades._rect(img, side, size - facades._px(0.08, storey), size - side, size, (70, 72, 74))
    return facades._finish(img)


def materials() -> dict[str, Material]:
    matt = {"ksAmbient": 0.38, "ksDiffuse": 0.5, "ksSpecular": 0.05, "ksSpecularEXP": 20.0}
    glass = {"ksAmbient": 0.35, "ksDiffuse": 0.5, "ksSpecular": 0.6, "ksSpecularEXP": 60.0}
    return {m: Material(m, m, properties=dict(glass if m == GLASS else matt)) for m in (DOORS, PANEL, GLASS, ROOF)}


def textures() -> dict[str, Image.Image]:
    return {DOORS: doors(), PANEL: facades.tiltpanel(), GLASS: facades.office("office_glass", 3.0),
            ROOF: facades.membrane()}


# -- meshes ------------------------------------------------------------------------------------------------------------

def build(records: list[dict], ctx: Context) -> Built:
    lane = next((r for r in ctx.records.get("pit_lane", []) if r["item"] == "lane"), None)
    if not records or lane is None:
        return Built()
    drive = shapely.LineString(lane["xy"])
    parts = {m: _Builder() for m in (DOORS, PANEL, GLASS, ROOF)}
    solid, zones, floors = _Builder(), [], {}

    def ac(e, n, h):
        return ctx.frame.to_ac(e, n, h)

    for r in records:
        poly = shapely.geometry.polygon.orient(_polygon(r["xy"]))
        ring = shapely.get_coordinates(poly.exterior)
        kind = r.get("of", r["item"])
        if r["item"] == "upper":
            under = next((f for p, f in floors.values() if p.intersects(poly)), None)
            if under is None:
                continue
            floor = base = under
        else:
            around = shapely.get_coordinates(shapely.segmentize(poly.exterior, 2.0))
            ground = np.asarray(ctx.ground(*around.T), dtype=float)
            if not np.isfinite(ground).any():
                continue
            # The floor is level with the pit lane's ground at the wall nearest the lane. A long row of garages stands
            # on a slope: it's level with the highest door there, and each door goes down to its own ground.
            near = np.argsort(shapely.distance(shapely.points(around), drive))[:max(len(around) // 4, 1)]
            front = ground[near][np.isfinite(ground[near])]
            level = np.max if kind == "garages" else np.median
            floor = float(level(front)) if len(front) else float(np.nanmax(ground))
            base = float(np.nanmin(ground)) - SINK_M
            floors[r["way"]] = poly, floor
            zones.append(poly)
        storey = STOREY_M[kind]
        z0, z1 = floor + r["from_storey"] * storey, floor + r["storeys"] * storey
        for (e0, n0), (e1, n1) in zip(ring[:-1], ring[1:]):
            length = math.hypot(e1 - e0, n1 - n0)
            if length < 0.05:
                continue
            out = np.array([n1 - n0, -(e1 - e0)]) / length  # the ring runs anticlockwise
            mid = np.array([(e0 + e1) / 2, (n0 + n1) / 2])
            to_lane = shapely.get_coordinates(shapely.ops.nearest_points(shapely.Point(mid), drive)[1])[0] - mid
            far = float(np.hypot(*to_lane))
            faces = 0 < far <= DOOR_REACH_M and out @ to_lane / far >= FACING
            normal = np.array([out[0], 0.0, -out[1]])

            def wall(material, lo, hi, repeat, v0, v1):
                parts[material].quad(ac(e0, n0, lo), ac(e1, n1, lo), ac(e1, n1, hi), ac(e0, n0, hi), normal,
                                     [(0, v0), (repeat, v0), (repeat, v1), (0, v1)])

            def door_row(lo, hi):
                """A door a bay, standing on the ground there, with the wall carried on above and below."""
                bays = max(round(length / BAY_M), 1)
                every = 4  # the ground is read this often along a bay
                at = np.linspace((e0, n0), (e1, n1), every * bays + 1)
                foot = np.asarray(ctx.ground(*(at + out * 0.3).T), dtype=float)
                foot = np.clip(np.where(np.isfinite(foot), foot, lo), base, lo)
                for k in range(0, every * bays, every):
                    a, b, own = at[k], at[k + every], foot[k:k + every + 1]
                    # No higher than the ground anywhere along the bay, or the wall under the door shows.
                    under = min(float((own - np.linspace(own[0], own[-1], every + 1)).min()), 0.0)
                    fa, fb = max(own[0] + under, base), max(own[-1] + under, base)
                    for material, la, lb, ha, hb, v0, v1 in (
                            (PANEL, base, base, fa, fb, 1.0, 0.9),
                            (DOORS, fa, fb, fa + hi - lo, fb + hi - lo, 1.0, 0.0),
                            (PANEL, fa + hi - lo, fb + hi - lo, hi, hi, 0.1, 0.0)):
                        if max(ha - la, hb - lb) > 0.005:
                            parts[material].quad(ac(*a, la), ac(*b, lb), ac(*b, hb), ac(*a, ha), normal,
                                                 [(0, v0), (1, v0), (1, v1), (0, v1)])

            has_doors = kind == "garages" and r["from_storey"] == 0 and faces and length >= BAY_M / 2
            if r["from_storey"] == 0 and not has_doors:
                wall(PANEL, base, floor, max(round(length / 6.0), 1), 1.0, 0.9)
            for k in range(r["from_storey"], r["storeys"]):
                lo, hi = floor + k * storey, floor + (k + 1) * storey
                if has_doors and k == 0:
                    door_row(lo, hi)
                elif (kind == "garages" and k > 0 and faces) or (kind == "tower" and k == r["storeys"] - 1):
                    wall(GLASS, lo, hi, max(round(length / 3.0), 1), 1.0, 0.0)
                else:
                    wall(PANEL, lo, hi, max(round(length / 6.0), 1), 1.0, 0.0)
            wall(PANEL, z1, z1 + PARAPET_M, max(round(length / 6.0), 1), 0.1, 0.0)
            parts[PANEL].quad(ac(e1, n1, z1), ac(e0, n0, z1), ac(e0, n0, z1 + PARAPET_M), ac(e1, n1, z1 + PARAPET_M),
                              -normal, [(0, 0.1), (1, 0.1), (1, 0), (0, 0)])
            if r["from_storey"] == 0:
                solid.quad(ac(e0, n0, base), ac(e1, n1, base), ac(e1, n1, floor + COLLIDER_M),
                           ac(e0, n0, floor + COLLIDER_M), normal, [(0, 1), (1, 1), (1, 0), (0, 0)])
        _flat(parts[ROOF], poly, z1, ac)
    meshes = [b.mesh(f"PITBUILDING_{m.removeprefix('pit_').upper()}", m) for m, b in parts.items() if b.count]
    if solid.count:
        meshes.append(solid.mesh("1WALL_PITBUILDINGS", PANEL, renderable=False))
    return Built(meshes, materials(), textures(), records, shapely.unary_union(zones) if zones else None)
