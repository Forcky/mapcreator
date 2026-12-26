"""Buildings: what each footprint is, how tall it stands, and its walls and roof as meshes.

A footprint comes with what its source says of it (`Building`): a kind (a house, a shed, a shop, an office block, a
factory, a public building), and where the source has them, its levels, height and roof shape. theLIST's footprints
carry a building type and no height (MEAN_HGT is empty statewide); OpenStreetMap's carry `building=*` and, in town
centres, often `building:levels` (about half of Hobart's CBD, Dec 2026). Where a region has both, a LIST footprint
takes the levels, height and roof shape of the OSM building that covers it (`join_osm`): OSM's attributes on the
State's footprint, never two footprints for one building.

A measured building (`core.measured_buildings`: a laser survey's outline with its eaves' and highest point's heights)
stands at those heights: its storeys are fitted to the eaves (`fit_eave`) and its roof takes the pitch they give.

What the source doesn't say is drawn from the kind, the footprint's size and how built-up its block is (`coverage`:
the share of the ground within COVERAGE_M that is under a roof). A town centre's shops and offices stand 2-8 storeys
where their blocks are covered, 1-2 elsewhere; houses stand 1 storey, some 2.

Roofs (`plan` picks one, `building_meshes` draws it):
- **Hipped** for any footprint shape: the roof's faces rise at one pitch from every eave and meet along the straight
  skeleton's hips, ridges and valleys, traced as the footprint's mitred inward offsets (`hipped`). Capped flat where
  it would rise more than MAX_RISE_M, as a wide building's roof is.
- **Gabled** for near-rectangular footprints (some houses, most sheds, low factories): a ridge along the long axis
  with every wall carried up to the slopes over it: a triangle at each end.
- **Flat behind a parapet** for shops, offices, apartments and public buildings of 3 storeys or more, and anything
  wider than a house: the walls run PARAPET_M past the roof, so from the street they read as a solid top edge.
- Houses and sheds have eaves: the roof reaches OVERHANG_M past the walls, with a soffit under it.
Before Dec 2026 only near-rectangles had a pitched roof; every other footprint, more than half of all houses, had a
flat lid at the top of its walls, which can't be seen from the road, so they read as roofless boxes.

Walls are textured per storey: the texture is one storey high and one window bay wide, and each wall takes a whole
number of bays, so windows stand whole and floors line up round a building. Shops and offices have a shopfront
storey at the street. The walls' lowest storey has an invisible collider (`1WALL_BUILDINGS`), so cars stop at
buildings; everything else is visual only. Meshes are grouped by CHUNK_M cells, so AC leaves out what's off screen.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely import STRtree
from shapely.errors import GEOSException

from mapcreator.core.scene import MAX_VERTICES, Z_SIGN, LocalFrame, Mesh

# -- what a building is --------------------------------------------------------

KINDS = ("house", "shed", "commercial", "industrial", "civic", "apartments", "structure", "unknown")

# theLIST's BUILD_TY (Dec 2026's values across Tasmania's caches).
LIST_KINDS = {
    "Residential Building": "house", "Hut": "house",
    "Shed": "shed",
    "Commercial Facility": "commercial", "Tourist Feature": "commercial", "Club": "commercial",
    "Accommodation": "apartments", "Care Facility": "apartments",
    "Industrial Facility": "industrial",
    "Education Centre": "civic", "Community Venue": "civic", "Administration Facility": "civic",
    "Place of Worship": "civic", "Emergency Facility": "civic", "Health Facility": "civic", "Hospital": "civic",
    "Cultural Centre": "civic", "Organisation": "civic", "Amenity": "civic",
    "Structure": "structure", "Ruin": "structure",
}
# OSM's building=* values (the common ones; anything else, and "yes", is unknown).
OSM_KINDS = {
    **{k: "house" for k in ("house", "detached", "semidetached_house", "bungalow", "terrace", "hut", "cabin",
                            "farm", "static_caravan")},
    **{k: "shed" for k in ("shed", "garage", "garages", "carport", "barn", "farm_auxiliary", "stable", "cowshed",
                           "greenhouse", "boathouse", "hangar", "sty")},
    **{k: "commercial" for k in ("commercial", "retail", "office", "supermarket", "hotel", "kiosk", "service",
                                 "pub", "restaurant")},
    **{k: "industrial" for k in ("industrial", "warehouse", "factory", "manufacture", "storage_tank", "silo")},
    **{k: "civic" for k in ("school", "university", "college", "kindergarten", "church", "cathedral", "chapel",
                            "hospital", "public", "civic", "government", "fire_station", "library", "museum",
                            "sports_hall", "train_station", "transportation")},
    **{k: "apartments" for k in ("apartments", "dormitory", "residential")},
    **{k: "structure" for k in ("roof", "ruins", "water_tower", "toilets", "bunker", "container")},
}
OSM_ROOFS = {"flat": "flat", "gabled": "gable", "hipped": "hip", "half-hipped": "hip", "pyramidal": "hip",
             "side_hipped": "hip", "mansard": "hip", "gambrel": "gable", "saltbox": "gable", "skillion": "flat"}


@dataclass
class Building:
    poly: shapely.Polygon
    kind: str = "unknown"
    levels: float | None = None  # storeys above ground, from the source
    height: float | None = None  # metres to the top of the roof, from the source
    roof: str | None = None  # "flat", "gable" or "hip", from the source
    coverage: float = 0.0  # share of the ground within COVERAGE_M under a roof (`select`)
    osm: bool = False  # its kind, levels, height or roof shape, or part of its outline, came from OpenStreetMap
    # A measured building (`core.measured_buildings`): the eaves' height above the ground at the footprint's middle, with
    # `height` its highest point above the same. None where the source has no such survey.
    eave: float | None = None
    source: str = ""  # where the outline or its heights came from, if not the region's one source (`buildings_credits`)


class Footprints(list):
    """The buildings' footprints alone, for what needs no more of them, and where they came from: each source's name
    (`Building.source`, "" for the region's one source)."""

    def __init__(self, buildings: list[Building]):
        super().__init__(b.poly for b in buildings)
        self.sources = {b.source for b in buildings}


def credits(sources, region) -> list:
    """The attributions of some buildings' sources (`Building.source`), the region's one source's first."""
    by_name = getattr(region, "buildings_credits", None) or {}
    own = getattr(region, "buildings_attribution", None)
    return [a for a in (own if s == "" else by_name.get(s) for s in sorted(sources)) if a is not None]


def from_osm_tags(poly: shapely.Polygon, tags: dict) -> Building:
    b = Building(poly, OSM_KINDS.get(str(tags.get("building", "")).strip().lower(), "unknown"))
    _take_osm(b, tags)
    if b.kind == "apartments" and tags.get("building") == "residential" and poly.area < 250:
        b.kind = "house"
    return b


def _number(value) -> float | None:
    m = re.match(r"\s*(\d+(?:\.\d+)?)", str(value or ""))
    return float(m.group(1)) if m else None


def _take_osm(b: Building, tags: dict) -> None:
    levels = _number(tags.get("building:levels"))
    height = _number(tags.get("height")) if "ft" not in str(tags.get("height", "")) else None
    roof = OSM_ROOFS.get(str(tags.get("roof:shape", "")).strip().lower())
    if levels is not None and 1 <= levels <= 90:
        b.levels, b.osm = levels, True
    if height is not None and 2.0 <= height <= 320.0:
        b.height, b.osm = height, True
    if roof is not None:
        b.roof, b.osm = roof, True


def join_osm(buildings: list[Building], osm: list[tuple[shapely.Polygon, dict]]) -> int:
    """Give each footprint the levels, height and roof shape of the OSM building over it: the one sharing the most
    ground, where that's at least half of either. Only OSM's attributes are taken, never its outline, and a kind the
    footprint's own source left unknown. Returns how many footprints took something."""
    osm = [(p, t) for p, t in osm if any(k in t for k in ("building:levels", "height", "roof:shape"))
           or OSM_KINDS.get(t.get("building", ""))]
    if not osm or not buildings:
        return 0
    polys = [p for p, _ in osm]
    tree = STRtree(polys)
    joined = 0
    for b in buildings:
        best, best_area = None, 0.0
        for j in tree.query(b.poly, predicate="intersects"):
            a = b.poly.intersection(polys[j]).area
            if a > best_area:
                best, best_area = j, a
        if best is None or best_area < 0.5 * min(b.poly.area, polys[best].area):
            continue
        tags = osm[best][1]
        before = (b.levels, b.height, b.roof, b.kind)
        _take_osm(b, tags)
        if b.kind == "unknown":
            b.kind = OSM_KINDS.get(tags.get("building", ""), "unknown")
            b.osm |= b.kind != "unknown"
        joined += (b.levels, b.height, b.roof, b.kind) != before
    return joined


# -- choosing the buildings ------------------------------------------------------

MIN_AREA_M2 = 6.0
MAX_AREA_M2 = 40_000.0  # a whole CBD block or a shopping centre; past it, an outline that isn't one building
COVERAGE_M = 50.0
SIMPLIFY_M = 0.3


def select(buildings: list[Building], centre_xy: np.ndarray, road_clear: shapely.Geometry,
           reach: float) -> list[Building]:
    """The buildings to draw: within `reach` of the centreline, clear of the road, of a plausible size. Each takes
    its block's `coverage`, counted over every footprint given (those beyond the reach too)."""
    line = shapely.LineString(centre_xy)
    shapely.prepare(road_clear)
    out, kept_from = [], []
    for k, b in enumerate(buildings):
        p = b.poly
        if p.area < MIN_AREA_M2 or p.area > MAX_AREA_M2:
            continue
        if line.distance(p) > reach or road_clear.intersects(p):
            continue
        simple = shapely.orient_polygons(p.simplify(SIMPLIFY_M), exterior_cw=False)
        if simple.is_empty or simple.geom_type != "Polygon":
            continue
        out.append(replace(b, poly=simple, coverage=0.0))
        kept_from.append(k)
    if out:
        everything = [b.poly for b in buildings]
        tree = STRtree(everything)
        area = np.array([p.area for p in everything])
        disc_area = shapely.Point(0, 0).buffer(COVERAGE_M, quad_segs=8).area
        for b, own in zip(out, kept_from):
            # The building's own footprint is left out of both sides: a school or hospital alone in a suburb would
            # otherwise cover its own disc and count as CBD.
            disc = b.poly.centroid.buffer(COVERAGE_M, quad_segs=8)
            idx = [i for i in tree.query(disc, predicate="intersects") if i != own]
            inside = [area[i] if disc.contains(everything[i]) else disc.intersection(everything[i]).area for i in idx]
            ground = disc_area - disc.intersection(everything[own]).area
            b.coverage = float(min(sum(inside) / max(ground, 1.0), 1.0))
    return out


# -- what to draw ----------------------------------------------------------------

# theLIST's footprints, Dec 2026: the middle half of Hobart's CBD buildings (GPO to Liverpool St) have 0.44-0.60 of the
# ground within COVERAGE_M under roofs, North Hobart's (terraces and the Elizabeth St shops) 0.23-0.35.
CBD_COVERAGE = 0.42
STOREY_M = {"house": 3.0, "apartments": 3.0, "shed": 3.0, "commercial": 3.6, "civic": 3.8, "industrial": 3.6,
            "structure": 3.0, "unknown": 3.2}
GROUND_EXTRA_M = 0.8  # a shop's or office's ground storey is taller than the rest
SINK_M = 0.4
PARAPET_M = 0.9
OVERHANG_M = 0.45
MAX_RISE_M = 4.5
HOUSE_PITCH_DEG = (20.0, 27.0)
SHED_PITCH_DEG = (8.0, 14.0)
FACTORY_PITCH_DEG = 6.0
HOUSE_WIDTH_M = 16.0  # a footprint whose inscribed width is past this isn't a house's roof
MAX_STOREYS_GUESSED = 8

# Wall looks: (material, the kinds they suit). Ground storeys of shops and offices take SHOPFRONT.
HOUSE_WALLS = ("weatherboard", "brick_red", "brick_cream", "render")
HOUSE_WALL_P = (0.35, 0.35, 0.15, 0.15)
SHED_WALLS = ("shed_zincalume", "shed_green", "shed_cream")
OFFICE_WALLS = ("office_glass", "office_render", "office_brick", "office_sandstone")
SHOPFRONT = "shopfront"
FACTORY_WALLS = ("shed_zincalume", "tiltpanel")
HOUSE_ROOFS = ("tiles_terracotta", "tiles_charcoal", "zincalume", "red", "green", "charcoal")
HOUSE_ROOF_P = (0.18, 0.17, 0.2, 0.15, 0.1, 0.2)
SHED_ROOFS = ("zincalume", "red", "green", "charcoal")
SHED_ROOF_P = (0.55, 0.15, 0.15, 0.15)
FLAT_ROOF = "membrane"


@dataclass
class Plan:
    storeys: int
    storey_m: float
    ground_m: float  # the street storey's height (taller for a shop)
    roof: str  # "hip", "gable" or "flat"
    pitch: float  # radians
    overhang: float
    parapet: float
    wall: str
    street_wall: str  # the street storey's material
    roof_material: str
    raised: float = 0.0  # how far the first floor stands above the ground: a measured house on stumps

    @property
    def eave_m(self) -> float:
        return self.raised + self.ground_m + self.storey_m * (self.storeys - 1)


def _rect(poly: shapely.Polygon) -> tuple[np.ndarray, np.ndarray, float]:
    rect = shapely.minimum_rotated_rectangle(poly)
    rc = np.asarray(rect.exterior.coords)[:4]
    sides = np.hypot(*np.diff(np.vstack([rc, rc[:1]]), axis=0).T)
    return rc, sides, poly.area / max(rect.area, 1e-6)


def _width(poly: shapely.Polygon) -> float:
    """About twice the footprint's inscribed radius: how wide its roof has to span."""
    try:
        r = shapely.maximum_inscribed_circle(poly, 0.25)
        return 2.0 * float(r.length)
    except Exception:  # noqa: BLE001 - only an estimate
        return float(min(_rect(poly)[1]))


MEASURED_SHED_M2 = 60.0
MEASURED_TALL_M = 9.0
MEASURED_RURAL = 0.10  # `coverage` under which a building stands in the country
MEASURED_SHED_PITCH_DEG = 16.0
MEASURED_HOUSE_WIDTH_M = 22.0  # a big country house: its pitch and low eaves say house where the width alone wouldn't


def measured_pitch(b: Building, width: float) -> float:
    """The pitch a measured building's heights give, in radians."""
    return float(np.arctan2(max(b.height - b.eave, 0.0), max(width / 2, 0.5)))


def measured_kind(b: Building, width: float, rect_like: bool) -> str:
    """What a measured outline nobody named is, from its size, height and pitch, and how built-up its surroundings
    are: a survey sees every garage, garden shed and farm shed."""
    area, slope = b.poly.area, np.degrees(measured_pitch(b, width))
    if b.eave >= MEASURED_TALL_M:  # taller than any shed
        return "commercial" if b.coverage >= CBD_COVERAGE else "apartments"
    if area < MEASURED_SHED_M2:
        return "shed"
    if b.coverage >= CBD_COVERAGE:
        return "commercial"
    rural = b.coverage < MEASURED_RURAL
    if rural and rect_like and slope < MEASURED_SHED_PITCH_DEG:
        return "shed"
    if area < 300 or (area <= 700 and width <= MEASURED_HOUSE_WIDTH_M and b.eave < 6.5 and slope >= 10.0):
        return "house"
    return "shed" if rural else "commercial"


def plan(b: Building, rng: np.random.Generator) -> Plan:
    """How one building is drawn. Takes exactly DRAWS draws from `rng`, whatever it draws, so a building left out
    still takes them and every other one is as it would be (`building_meshes`)."""
    u = rng.random(DRAWS)
    kind, area = b.kind, b.poly.area
    rc, sides, fill = _rect(b.poly)
    width = _width(b.poly)
    rect_like = fill > 0.88
    if kind == "unknown" and b.eave is not None:
        kind = measured_kind(b, width, rect_like)
    if kind == "unknown":
        kind = "house" if area < 300 and b.coverage < CBD_COVERAGE else (
            "shed" if area < 60 else "commercial")
    if kind == "structure":
        kind = "shed"
    wide = HOUSE_WIDTH_M if b.eave is None else MEASURED_HOUSE_WIDTH_M
    if kind == "house" and (width > wide or area > 700):
        kind = "apartments" if area < 2500 else "commercial"
    dense = b.coverage >= CBD_COVERAGE

    storey_m = STOREY_M.get(kind, 3.2)
    ground_m = storey_m
    # Storeys: the source's, else guessed from the kind and how built-up the block is.
    if b.levels is not None:
        storeys = int(max(1, round(b.levels)))
    elif kind in ("house",):
        storeys = 2 if (area > 160 and u[0] < 0.22) or (dense and u[0] < 0.5) else 1
    elif kind == "shed":
        storeys = 1
    elif kind == "industrial":
        storeys = 1
    elif kind == "apartments":
        storeys = 2 + int(u[0] < 0.5) + (int(np.floor(-np.log(max(u[1], 1e-9)) * 1.5)) if dense else 0)
    else:  # commercial, civic
        if dense:
            # OSM's mapped levels in Hobart's CBD (Dec 2026): mostly 2, a fifth 3, a tenth 4-7, a few 10-15.
            storeys = 2 + int(np.floor(-np.log(max(u[1], 1e-9)) * (0.8 + min(area, 4000) / 2000)))
        else:
            storeys = 2 if u[1] < 0.3 else 1
    storeys = int(min(storeys, MAX_STOREYS_GUESSED if b.levels is None else 90))

    if kind == "shed":
        storey_m = 3.0 if area < 120 else min(3.0 + area / 150, 7.0)  # a farm shed or workshop stands taller
        ground_m = storey_m
    elif kind == "industrial":
        storey_m = ground_m = min(5.0 + area / 800, 9.0)
    elif kind in ("commercial", "civic") or (kind == "apartments" and dense):
        ground_m = storey_m + GROUND_EXTRA_M

    # Roof.
    house_like = kind in ("house", "shed") or (kind == "apartments" and storeys <= 3 and width <= HOUSE_WIDTH_M)
    roof = b.roof
    slope = None if b.eave is None else measured_pitch(b, width)
    if roof is None and slope is not None and slope < MEASURED_FLAT and (house_like or kind == "industrial"):
        roof = "flat"
    if roof is None:
        if kind == "shed":
            roof = "gable" if rect_like else "hip"
        elif house_like:
            roof = "gable" if rect_like and min(sides) <= 14.0 and u[2] < 0.45 else "hip"
        elif kind == "industrial" and rect_like and min(sides) <= 45.0:
            roof = "gable"
        elif kind in ("commercial", "civic") and not dense and storeys <= 2 and width <= 14.0:
            roof = "gable" if rect_like and u[2] < 0.5 else "hip"
        else:
            roof = "flat"
    if roof == "gable" and not rect_like:
        roof = "hip"
    if kind == "shed":
        pitch = np.radians(SHED_PITCH_DEG[0] + (SHED_PITCH_DEG[1] - SHED_PITCH_DEG[0]) * u[3])
    elif kind == "industrial":
        pitch = np.radians(FACTORY_PITCH_DEG)
    else:
        pitch = np.radians(HOUSE_PITCH_DEG[0] + (HOUSE_PITCH_DEG[1] - HOUSE_PITCH_DEG[0]) * u[3])
    if slope is not None:
        pitch = float(np.clip(slope, *MEASURED_PITCH))
    overhang = 0.0 if roof == "flat" else (OVERHANG_M if kind != "industrial" else 0.25)
    if kind == "shed":
        overhang = 0.15
    parapet = PARAPET_M if roof == "flat" else 0.0
    if roof == "flat" and kind in ("house", "shed"):
        parapet = 0.3

    # Materials.
    if kind in ("house", "apartments") and house_like:
        wall = HOUSE_WALLS[_pick(u[4], HOUSE_WALL_P)]
        street_wall = wall
    elif kind == "shed":
        wall = street_wall = SHED_WALLS[_pick(u[4], (0.6, 0.2, 0.2))]
    elif kind == "industrial":
        wall = street_wall = FACTORY_WALLS[int(u[4] < 0.5)]
    else:
        wall = OFFICE_WALLS[_pick(u[4], (0.3, 0.3, 0.25, 0.15) if dense else (0.1, 0.4, 0.35, 0.15))]
        street_wall = SHOPFRONT if kind == "commercial" or dense else wall
    if roof == "flat":
        roof_material = FLAT_ROOF if parapet >= PARAPET_M else "zincalume"
    elif kind in ("shed", "industrial"):
        roof_material = SHED_ROOFS[_pick(u[5], SHED_ROOF_P)]
    else:
        roof_material = HOUSE_ROOFS[_pick(u[5], HOUSE_ROOF_P)]

    p = Plan(storeys, storey_m, ground_m, roof, float(pitch), overhang, parapet, wall, street_wall, roof_material)
    if b.eave is not None:
        fit_eave(p, b, b.eave)
    elif b.height is not None:  # the source's height is to the top of the roof
        rise = 0.0 if roof == "flat" else min(np.tan(pitch) * width / 2, MAX_RISE_M)
        eave = max(b.height - rise, 2.4)
        if b.levels is None:
            p.storeys = max(1, int(round((eave - (p.ground_m - p.storey_m)) / p.storey_m)))
        scale = eave / p.eave_m
        p.storey_m *= scale
        p.ground_m *= scale
    return p


DRAWS = 6

MEASURED_FLAT = np.radians(5.0)  # a measured roof this flat is drawn flat
MEASURED_PITCH = (np.radians(6.0), np.radians(35.0))  # past these the top is a tree or a chimney, or the eaves a blur
MIN_WALL_M = 2.2
MAX_STOREY_M = 3.3  # a house's storey; more wall than its storeys take is the stumps under it
MAX_RAISED_M = 2.6


def fit_eave(p: Plan, b: Building, eave: float) -> None:
    """Fit a plan's storeys to measured eaves, `eave` above the floor: a house on stumps gets its floor raised, a shed
    one tall wall, anything else as many storeys as fit, stretched or squeezed to it."""
    eave = max(eave, MIN_WALL_M)
    p.raised = 0.0
    if p.wall in HOUSE_WALLS:
        n = max(1, round(eave / 3.0 - 0.2))
        if b.levels is not None and 2.3 <= eave / round(b.levels) <= MAX_STOREY_M + MAX_RAISED_M / round(b.levels):
            n = int(round(b.levels))
        p.storeys, p.storey_m = n, min(eave / n, MAX_STOREY_M)
        p.ground_m, p.raised = p.storey_m, eave - n * p.storey_m
        return
    if p.wall in SHED_WALLS + FACTORY_WALLS:
        p.storeys, p.storey_m, p.ground_m = 1, eave, eave
        return
    extra = p.ground_m - p.storey_m
    n = max(1, round((eave - extra) / p.storey_m + 0.25))  # two low storeys sooner than one shopfront 5.5 m tall
    if b.levels is not None and 2.5 <= eave / round(b.levels) <= 5.5:
        n = int(round(b.levels))
    scale = eave / (extra + n * p.storey_m)
    p.storeys, p.storey_m, p.ground_m = n, p.storey_m * scale, p.ground_m * scale


def _pick(u: float, p) -> int:
    return int(min(np.searchsorted(np.cumsum(p) / np.sum(p), u, side="right"), len(p) - 1))


# KN5 values for the looks that aren't the track stage's plain walls or roofs (`track_stage.MATERIAL_PROPS`).
MATERIAL_PROPS = {
    "wall_office_glass": {"ksAmbient": 0.35, "ksDiffuse": 0.5, "ksSpecular": 0.6, "ksSpecularEXP": 60.0},
    "wall_shopfront": {"ksAmbient": 0.38, "ksDiffuse": 0.55, "ksSpecular": 0.35, "ksSpecularEXP": 40.0},
}


def materials_used(meshes: list[Mesh]) -> list[str]:
    """The scene materials the building meshes use: `wall_<look>`, `roof_<look>`, `soffit` and `parapet`."""
    return sorted({m.material for m in meshes if m.name.startswith("BUILDING_")})


def texture(material: str):
    """The texture for a scene material `materials_used` names (`core.facades`)."""
    from mapcreator.core import facades

    look = material.removeprefix("roof_").removeprefix("wall_")
    return facades.draw(look, BAY_M.get(look, ROOF_TILE_M))


# -- meshes --------------------------------------------------------------------

CHUNK_M = 500.0
COLLIDER_M = 4.0  # the collider reaches this far above the highest ground under the walls
# Only buildings this close to the centreline get a collider: a car leaving the road reaches no further (trees' trunk
# colliders stop 20 m past the edge), and a collider round every building out to 600 m was most of the physics mesh.
COLLIDER_REACH_M = 60.0
GROUND_STEP_M = 2.0
BAY_M = {"weatherboard": 4.5, "brick_red": 4.5, "brick_cream": 4.5, "render": 4.5, "shed_zincalume": 4.0,
         "shed_green": 4.0, "shed_cream": 4.0, "tiltpanel": 6.0, "office_glass": 3.0, "office_render": 3.6,
         "office_brick": 3.6, "office_sandstone": 3.6, "shopfront": 5.0}
ROOF_TILE_M = 4.0
PLINTH_V = (0.97, 1.0)  # the texture's plain band at its foot, for a wall's part below the floor
LOWER_CLEAR_M = 0.2  # a storey under the floor of a house on a slope starts this far above the ground
GABLE_V = (0.0, 0.06)  # and above them, for a gable end


class _Builder:
    def __init__(self) -> None:
        self.pos: list = []
        self.nrm: list = []
        self.uv: list = []
        self.tri: list = []
        self.count = 0

    def quad(self, a, b, c, d, normal, uvs) -> None:
        self.pos.extend([a, b, c, d])
        self.nrm.extend([normal] * 4)
        self.uv.extend(uvs)
        i = self.count
        self.tri.extend([[i, i + 1, i + 2], [i, i + 2, i + 3]])
        self.count += 4

    def triangle(self, a, b, c, normal, uvs) -> None:
        self.pos.extend([a, b, c])
        self.nrm.extend([normal] * 3)
        self.uv.extend(uvs)
        i = self.count
        self.tri.append([i, i + 1, i + 2])
        self.count += 3

    def triangles(self, pos: np.ndarray, normals: np.ndarray, uvs: np.ndarray) -> None:
        """Many at once: corners (n, 3, 3), a normal each (n, 3), and UVs (n, 3, 2)."""
        n = len(pos)
        self.pos.extend(pos.reshape(-1, 3).tolist())
        self.nrm.extend(np.repeat(normals, 3, axis=0).tolist())
        self.uv.extend(uvs.reshape(-1, 2).tolist())
        self.tri.extend((self.count + np.arange(3 * n).reshape(-1, 3)).tolist())
        self.count += 3 * n

    def mesh(self, name: str, material: str, renderable: bool = True) -> Mesh:
        pos = np.array(self.pos, dtype=float)
        nrm = np.array(self.nrm, dtype=float)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        tri = np.array(self.tri, dtype=np.int64)
        p0, p1, p2 = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
        flip = (np.cross(p1 - p0, p2 - p0) * nrm[tri].mean(axis=1)).sum(axis=1) < 0
        tri[flip] = tri[flip][:, [0, 2, 1]]
        uv = np.array(self.uv, dtype=float)
        # One vertex where faces in one plane meet (a roof face's triangles share position, normal and UV).
        rows = np.round(np.column_stack([pos * 1000, nrm * 1000, uv * 1000])).astype(np.int64)
        _, first, inverse = np.unique(rows, axis=0, return_index=True, return_inverse=True)
        tri = inverse.ravel()[tri]
        return Mesh(name, material, pos[first].astype(np.float32), nrm[first].astype(np.float32),
                    uv[first].astype(np.float32), tri, renderable=renderable)


class _Sink:
    """Takes a left-out building's faces and forgets them."""

    def __getitem__(self, _key):
        return self

    def quad(self, *a) -> None:
        pass

    def triangle(self, *a) -> None:
        pass

    def triangles(self, *a) -> None:
        pass


def building_meshes(buildings: list[Building], dem_sample, frame: LocalFrame, rng: np.random.Generator,
                    keep: np.ndarray | None = None, summary: dict | None = None,
                    centre_xy: np.ndarray | None = None, drawn_ground=None) -> list[Mesh]:
    """Walls, roofs and colliders for the buildings. Those `keep` marks False aren't built, but take their random
    draws all the same, so every other building (and everything drawn from `rng` after them) is as it would be. Given
    the centreline (`centre_xy`), only buildings within COLLIDER_REACH_M of it get a collider; else all do. `drawn_ground`: a sampler of the ground
    as drawn beside the road (`street_ground`), where it isn't the elevation model's: floors stand above that too."""
    near = None
    if centre_xy is not None and len(buildings):
        line = shapely.LineString(np.asarray(centre_xy)[:, :2])
        near = shapely.distance(line, [b.poly for b in buildings]) <= COLLIDER_REACH_M
    groups: dict[tuple, _Builder] = {}
    collider = _Builder()
    sink = _Sink()
    counts = {"roof": {"hip": 0, "gable": 0, "flat": 0}, "roof_fallback": 0, "roof_skipped": 0,
              "storeys_from_source": 0, "storeys_guessed": 0, "measured": 0, "max_storeys": 0, "kinds": {}}

    def ac(e, n, h):
        """`frame.to_ac`, but as three values: called for every corner, and making an array each time was slow."""
        return e - frame.e0, h - frame.h0, Z_SIGN * (n - frame.n0)

    def ac_dir(de, dn, dh):
        return np.array([de, dh, -dn], dtype=float)

    for k, b in enumerate(buildings):
        p = plan(b, rng)
        if keep is not None and not keep[k]:
            continue
        ring = np.asarray(b.poly.exterior.coords)[:-1]
        # The ground along the walls, not only at the corners: a long wall over a hump or a dip would otherwise sink
        # into it or stand off it.
        along = shapely.get_coordinates(shapely.segmentize(b.poly.exterior, GROUND_STEP_M))
        ground = dem_sample(along[:, 0], along[:, 1])
        if not np.isfinite(ground).any():
            continue
        c = b.poly.centroid
        cell = (int(np.floor((c.x - frame.e0) / CHUNK_M)), int(np.floor((c.y - frame.n0) / CHUNK_M)))

        def group(kind: str, material: str) -> _Builder:
            key = (kind, ("roof_" if kind == "roof" else "wall_" if kind == "wall" else "") + material, cell)
            if key not in groups:
                groups[key] = _Builder()
            return groups[key]

        counts["roof"][p.roof] += 1
        counts["storeys_from_source" if b.levels is not None or b.height is not None else "storeys_guessed"] += 1
        counts["measured"] += b.eave is not None
        counts["kinds"][b.kind] = counts["kinds"].get(b.kind, 0) + 1
        base = float(np.nanmin(ground)) - SINK_M
        shown = ground if drawn_ground is None else np.fmax(ground, drawn_ground(along[:, 0], along[:, 1]))
        floor = float(np.nanmax(shown))
        if b.eave is not None:
            # Measured from the ground under the middle; the floor is at the highest ground round the walls.
            middle = float(np.ravel(dem_sample(np.array([c.x]), np.array([c.y])))[0])
            if np.isfinite(middle):
                fit_eave(p, b, b.eave - (floor - middle))
        counts["max_storeys"] = max(counts["max_storeys"], p.storeys)
        eave = floor + p.eave_m
        _walls(ring, base, floor + p.raised, eave, p, group, ac, ac_dir, along, shown)
        if near is None or near[k]:
            _collider(ring, base, min(eave, floor + COLLIDER_M), collider, ac, ac_dir)
        roof = group("roof", p.roof_material)
        if p.roof == "flat":
            _flat_or_none(roof, b.poly, eave, ac, counts)
            if p.parapet > 0:
                _parapet(ring, eave, eave + p.parapet, p, group, ac, ac_dir)
        elif p.roof == "gable":
            try:
                _gable(roof, group("wall", p.wall), group("soffit", "soffit"), b.poly, eave, p, ac, ac_dir)
            except GEOSException:
                counts["roof_fallback"] += 1
                _flat_or_none(roof, b.poly, eave, ac, counts)
        elif not _hipped(roof, group("soffit", "soffit"), b.poly, eave, p, ac):
            counts["roof_fallback"] += 1  # a footprint GEOS can't skeletonise gets a flat roof, not a failed build
            _flat_or_none(roof, b.poly, eave, ac, counts)
    out = []
    if collider.count:
        out.append(collider.mesh("1WALL_BUILDINGS", "walls", renderable=False))  # solid: cars stop at buildings
    names = {"wall": "BUILDING_WALL", "roof": "BUILDING_ROOF", "soffit": "BUILDING_SOFFIT"}
    for (kind, material, cell), g in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        if g.count:
            short = material.removeprefix("roof_").removeprefix("wall_").upper()
            out.append(g.mesh(f"{names[kind]}_{short}_{_cell_name(cell)}", material))
    if summary is not None:
        summary.update(counts)
    return split(out)


def _cell_name(cell: tuple[int, int]) -> str:
    return f"{'E' if cell[0] >= 0 else 'W'}{abs(cell[0])}{'N' if cell[1] >= 0 else 'S'}{abs(cell[1])}"


def _edges(ring: np.ndarray):
    for (e0, n0), (e1, n1) in zip(ring, np.roll(ring, -1, axis=0)):
        length = float(np.hypot(e1 - e0, n1 - n0))
        if length >= 0.05:
            yield e0, n0, e1, n1, length


def _bays(length: float, bay: float) -> tuple[float, float]:
    """The u span of a wall `length` long: a whole number of bays, or a plain strip of the texture's margin if the wall
    is too short for a window."""
    if length < 0.6 * bay:
        return 0.0, 0.15 * length / (0.6 * bay)
    return 0.0, float(max(1, round(length / bay)))


def _below(e0, n0, e1, n1, base, floor, bays: int, p: Plan, along, shown) -> list[tuple[float, float, int]]:
    """How many whole storeys fit under the floor along a wall on a slope, as (from, to, storeys) runs in shares of its
    length: bay by bay, each storey's own floor LOWER_CLEAR_M over the highest ground there."""
    if p.wall in SHED_WALLS + FACTORY_WALLS or floor - base < p.storey_m:
        return [(0.0, 1.0, 0)]
    d = np.array([e1 - e0, n1 - n0])
    t = (along - [e0, n0]) @ d / (d @ d)
    on = np.flatnonzero((np.hypot(*(along - [e0, n0] - np.outer(t, d)).T) < 0.05) & (t > -1e-6) & (t < 1 + 1e-6))
    on = on[np.argsort(t[on])]
    at, high = t[on], shown[on]
    cuts = np.linspace(0.0, 1.0, bays + 1)
    out: list[tuple[float, float, int]] = []
    for a, b in zip(cuts, cuts[1:]):
        inside = high[(at > a) & (at < b)]
        top = np.nanmax(np.concatenate([np.interp([a, b], at, high), inside])) if len(at) else np.nan
        n = max(int((floor - top - LOWER_CLEAR_M) // p.storey_m), 0) if np.isfinite(top) else 0
        if out and out[-1][2] == n:
            out[-1] = (out[-1][0], b, n)
        else:
            out.append((a, b, n))
    return out


def _walls(ring, base, floor, eave, p: Plan, group, ac, ac_dir, along, shown) -> None:
    """Outward-facing walls (the exterior ring is counter-clockwise): the part below the floor, the street storey, then
    the upper storeys one texture row each. Below the floor are as many storeys as the slope leaves room for (`_below`,
    from the ground as shown at the points `along` the walls), then a plain base (the texture's plinth band)."""
    street = floor + p.ground_m
    for e0, n0, e1, n1, length in _edges(ring):
        out_n = ac_dir((n1 - n0) / length, -(e1 - e0) / length, 0.0)
        u0, u1 = _bays(length, BAY_M[p.street_wall])
        g = group("wall", p.street_wall)
        if floor - base > 0.01:
            wide = _bays(length, BAY_M[p.wall])[1]
            for a, b, storeys in _below(e0, n0, e1, n1, base, floor, max(int(wide), 1), p, along, shown):
                (ea, na), (eb, nb) = ((e0 + (e1 - e0) * f, n0 + (n1 - n0) * f) for f in (a, b))
                foot = floor - storeys * p.storey_m
                plain = g if storeys == 0 else group("wall", p.wall)
                plain.quad(ac(ea, na, base), ac(eb, nb, base), ac(eb, nb, foot), ac(ea, na, foot), out_n,
                           [(u0, PLINTH_V[1]), (u1, PLINTH_V[1]), (u1, PLINTH_V[0]), (u0, PLINTH_V[0])])
                if storeys:
                    plain.quad(ac(ea, na, foot), ac(eb, nb, foot), ac(eb, nb, floor), ac(ea, na, floor), out_n,
                               [(a * wide, storeys), (b * wide, storeys), (b * wide, 0.0), (a * wide, 0.0)])
        top = min(street, eave)
        g.quad(ac(e0, n0, floor), ac(e1, n1, floor), ac(e1, n1, top), ac(e0, n0, top), out_n,
               [(u0, 1.0), (u1, 1.0), (u1, 1.0 - (top - floor) / p.ground_m), (u0, 1.0 - (top - floor) / p.ground_m)])
        if eave > street + 0.01:
            u0, u1 = _bays(length, BAY_M[p.wall])
            rows = (eave - street) / p.storey_m
            g = group("wall", p.wall)
            g.quad(ac(e0, n0, street), ac(e1, n1, street), ac(e1, n1, eave), ac(e0, n0, eave), out_n,
                   [(u0, rows), (u1, rows), (u1, 0.0), (u0, 0.0)])


def _parapet(ring, eave, top, p: Plan, group, ac, ac_dir) -> None:
    """The parapet: the walls on past the roof, outside in the wall's texture, inside plain."""
    for e0, n0, e1, n1, length in _edges(ring):
        out_n = ac_dir((n1 - n0) / length, -(e1 - e0) / length, 0.0)
        u0, u1 = _bays(length, BAY_M[p.wall])
        group("wall", p.wall).quad(ac(e0, n0, eave), ac(e1, n1, eave), ac(e1, n1, top), ac(e0, n0, top), out_n,
                                   [(u0, GABLE_V[1]), (u1, GABLE_V[1]), (u1, GABLE_V[0]), (u0, GABLE_V[0])])
        group("soffit", "parapet").quad(ac(e1, n1, eave), ac(e0, n0, eave), ac(e0, n0, top), ac(e1, n1, top), -out_n,
                                        [(0, 0), (length / 4, 0), (length / 4, 0.25), (0, 0.25)])


def _collider(ring, base, top, b: _Builder, ac, ac_dir) -> None:
    for e0, n0, e1, n1, length in _edges(ring):
        out_n = ac_dir((n1 - n0) / length, -(e1 - e0) / length, 0.0)
        b.quad(ac(e0, n0, base), ac(e1, n1, base), ac(e1, n1, top), ac(e0, n0, top), out_n,
               [(0, 1), (1, 1), (1, 0), (0, 0)])


def _flat_or_none(roof, poly: shapely.Polygon, height: float, ac, counts: dict) -> None:
    """A flat roof; a footprint GEOS can't even triangulate is left without one (counted), not a failed build."""
    try:
        tris = shapely.constrained_delaunay_triangles(poly)
    except GEOSException:
        counts["roof_skipped"] += 1
        return
    _flat(roof, poly, height, ac, tris)


def _flat(roof, poly: shapely.Polygon, height: float, ac, tris=None) -> None:
    # UVs from the building's own corner: map coordinates (millions of metres) lose their fraction in float32.
    e0, n0 = np.floor(poly.bounds[:2])
    for t in (tris if tris is not None else shapely.constrained_delaunay_triangles(poly)).geoms:
        c = np.asarray(t.exterior.coords)[:3]
        roof.triangle(*(ac(e, n, height) for e, n in c), np.array([0.0, 1.0, 0.0]),
                      [((e - e0) / ROOF_TILE_M, (n - n0) / ROOF_TILE_M) for e, n in c])


def _soffit(soffit, outer: shapely.Geometry, inner: shapely.Polygon, height: float, ac) -> None:
    try:
        band = outer.difference(inner)
        if band.is_empty or band.area < 0.05:
            return
        tris = shapely.constrained_delaunay_triangles(band)
    except GEOSException:  # the eaves' underside is a detail: leave it out rather than fail the build
        return
    e0, n0 = np.floor(inner.bounds[:2])
    for t in tris.geoms:
        c = np.asarray(t.exterior.coords)[:3]
        soffit.triangle(*(ac(e, n, height) for e, n in c), np.array([0.0, -1.0, 0.0]),
                        [((e - e0) / 4, (n - n0) / 4) for e, n in c])


def _roof_faces(roof, pts_enh: np.ndarray, poly_origin, ac) -> None:
    """Roof triangles, (n, 3, 3) easting, northing, height; UVs run across and down each one's slope, so a sheet's
    ribs and a tile's courses follow the fall."""
    pts = np.asarray(pts_enh, float).reshape(-1, 3, 3)
    n = np.cross(pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0])
    n = np.where(n[:, 2:3] < 0, -n, n)
    norm = np.linalg.norm(n, axis=1)
    ok = norm >= 1e-9
    if not ok.any():
        return
    pts, n = pts[ok], n[ok] / norm[ok, None]
    down = n[:, :2].copy()
    down[np.hypot(down[:, 0], down[:, 1]) < 1e-6] = (0.0, -1.0)
    down = down / np.hypot(down[:, 0], down[:, 1])[:, None]
    slope = 1.0 / np.maximum(n[:, 2], 0.2)
    x, y = (pts[:, :, k] - poly_origin[k] for k in (0, 1))
    dx, dy = down[:, :1], down[:, 1:]
    uv = np.stack([(x * -dy + y * dx) / ROOF_TILE_M, (x * dx + y * dy) * slope[:, None] / ROOF_TILE_M], axis=-1)
    roof.triangles(np.stack(ac(pts[:, :, 0], pts[:, :, 1], pts[:, :, 2]), axis=-1),
                   np.column_stack([n[:, 0], n[:, 2], -n[:, 1]]), uv)


def _gable(roof, walls, soffit, poly: shapely.Polygon, eave: float, p: Plan, ac, ac_dir) -> None:
    """A ridge along the minimum rectangle's long axis, two slopes down to eaves `p.overhang` past the long walls, and
    every wall carried up to the slopes over it: a triangle at each end of a rectangle, and on a footprint with a
    notch, the wall set back in it too (a triangle on the rectangle's end hung clear of that one, in game, Dec 2026)."""
    rc, sides, _ = _rect(poly)
    if sides[0] < sides[1]:  # long edges 0-1 and 2-3
        rc = np.roll(rc, -1, axis=0)
        sides = np.roll(sides, -1)
    a, b, c, d = rc
    span = float(sides[1])
    slope = min(np.tan(p.pitch) * span / 2, MAX_RISE_M) / max(span / 2, 1e-6)
    across = (d - a) / max(np.linalg.norm(d - a), 1e-9)  # from edge a-b towards edge d-c
    middle = (a + d) / 2
    ridge = np.array([middle, (b + c) / 2])
    long = (ridge[1] - ridge[0]) / max(np.linalg.norm(ridge[1] - ridge[0]), 1e-9)

    def height(pts):
        """The roof over points (n, 2)."""
        return eave + slope * (span / 2 - np.abs((np.asarray(pts)[:, :2] - middle) @ across))

    # The slopes cover the footprint and `p.overhang` past its long walls, never past its ends.
    over = across * p.overhang
    cover = shapely.union_all([shapely.convex_hull(shapely.MultiPoint(np.vstack([e + over, e - over])))
                               for e in np.stack([np.asarray(poly.exterior.coords)[:-1],
                                                  np.asarray(poly.exterior.coords)[1:]], axis=1)] + [poly])
    origin = np.floor(np.asarray(poly.bounds[:2]))
    far = 2.0 * float(np.hypot(*sides[:2]))
    parts = []
    for sign in (1.0, -1.0):
        half = shapely.Polygon(np.vstack([ridge[0] - long * far, ridge[1] + long * far,
                                          ridge[1] + long * far + across * sign * far,
                                          ridge[0] - long * far + across * sign * far]))
        parts.append((sign, shapely.constrained_delaunay_triangles(_clean(cover.intersection(half))).geoms,
                      shapely.constrained_delaunay_triangles(_clean(cover.difference(poly).intersection(half))).geoms
                      if p.overhang > 0 else ()))
    for sign, tops, unders in parts:
        for t in tops:
            pts = np.asarray(t.exterior.coords)[:3, :2]
            _roof_faces(roof, np.column_stack([pts, height(pts)])[None], origin, ac)
        down = across * -sign * slope  # the slope's underside: it falls away from the ridge
        under = np.array([*down, -1.0]) / np.hypot(slope, 1.0)
        for t in unders:
            pts = np.asarray(t.exterior.coords)[:3, :2]
            soffit.triangle(*(ac(e, n, h) for (e, n), h in zip(pts, height(pts))), ac_dir(*under),
                            [((e - origin[0]) / 4, (n - origin[1]) / 4) for e, n in pts])
    bay = BAY_M[p.wall]
    for e0, n0, e1, n1, length in _edges(np.asarray(poly.exterior.coords)[:-1]):
        p0, p1 = np.array([e0, n0]), np.array([e1, n1])
        o0, o1 = (p0 - middle) @ across, (p1 - middle) @ across
        line = [p0, p0 + (p1 - p0) * o0 / (o0 - o1), p1] if o0 * o1 < -1e-9 else [p0, p1]
        out_n = ac_dir((n1 - n0) / length, -(e1 - e0) / length, 0.0)
        wide = _bays(length, bay)[1]
        for q0, q1 in zip(line, line[1:]):
            h0, h1 = height([q0, q1])
            if max(h0, h1) - eave < 0.01:
                continue
            u0, u1 = (wide * np.linalg.norm(q - p0) / length for q in (q0, q1))
            v0, v1 = (GABLE_V[1] + (GABLE_V[0] - GABLE_V[1]) * (h - eave) / max(slope * span / 2, 1e-6)
                      for h in (h0, h1))
            low = [(ac(*q0, eave), (u0, GABLE_V[1])), (ac(*q1, eave), (u1, GABLE_V[1]))]
            high = [(ac(*q, h), (u, v)) for q, h, u, v in ((q1, h1, u1, v1), (q0, h0, u0, v0)) if h - eave >= 0.01]
            corners = low + high
            (walls.triangle if len(corners) == 3 else walls.quad)(*(q for q, _ in corners), out_n,
                                                                  [uv for _, uv in corners])


RING_STEP_M = 0.3


def hipped_faces(poly: shapely.Polygon, pitch: float, max_rise: float = MAX_RISE_M) -> list[np.ndarray]:
    """A hipped roof over any footprint, as triangles (k, 3, 3) of (along, across, rise above the eaves) in the
    footprint's own coordinates: the straight skeleton's roof, traced as mitred inward offsets of the outline. Between
    two offsets with the same vertices each face is the quad joining them, exactly planar; where the outline's shape
    changes (a hip meets the ridge, a wing splits off) the RING_STEP_M band between is triangulated as it stands.
    Capped flat at `max_rise`."""
    slope = np.tan(pitch)
    d_cap = max_rise / slope
    inradius = _width(poly) / 2 + RING_STEP_M
    ds = np.arange(RING_STEP_M, min(d_cap, inradius) + 1e-9, RING_STEP_M)
    if d_cap <= inradius:
        ds = np.append(ds[ds < d_cap - 1e-6], d_cap)
    offsets = shapely.buffer(np.full(len(ds), poly, dtype=object), -ds, join_style="mitre", mitre_limit=50.0)
    faces: list[np.ndarray] = []
    last, last_d = _rings(poly), 0.0
    prev, prev_d = last, 0.0
    capped = False
    for d, g in zip(ds, offsets):
        cur = _clean(g)
        rings = _rings(cur) if cur is not None else []
        if not rings:  # nothing left, or a sliver too thin to have an outline
            break
        if _matches(last, last_d, rings, d):
            prev, prev_d = rings, d
        else:
            faces += _band_quads(last, last_d, prev, prev_d, slope)
            faces += _band_cdt(prev, prev_d, cur, d, slope)
            last, last_d = rings, d
            prev, prev_d = rings, d
        capped = d >= d_cap - 1e-9
    # The top: what's left of the last offset, flat at its own height (a ridge's sliver, or a wide roof's cap).
    faces += _band_quads(last, last_d, prev, prev_d, slope)
    faces += _cap(prev, prev_d * slope)
    del capped
    return _merge_planes([f for f in faces if f is not None])


def _merge_planes(faces: list[np.ndarray]) -> list[np.ndarray]:
    """The roof's triangles joined face by face and triangulated again: the offsets leave each face in a strip of
    bands, four to ten times the triangles it needs. Triangles in one plane (to a centimetre) are unioned in plan and
    the outline triangulated; each corner keeps the height it had, so neighbouring faces still meet exactly."""
    if len(faces) < 3:
        return faces
    tri = np.array(faces)
    u, v = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    n = np.cross(u, v)
    area2 = np.linalg.norm(n, axis=1)
    keep = area2 > 1e-9
    tri, n, area2 = tri[keep], n[keep], area2[keep]
    n = n / area2[:, None] * np.sign(n[:, 2:3] + 1e-12)
    off = (n * tri[:, 0]).sum(axis=1)
    key = np.column_stack([np.round(n * 200), np.round(off * 50)]).astype(np.int64)
    corners = tri.reshape(-1, 3)
    lookup = cKDTree(corners[:, :2])
    _, group = np.unique(key, axis=0, return_inverse=True)
    planes = np.split(np.argsort(group.ravel(), kind="stable"), np.cumsum(np.bincount(group.ravel()))[:-1])
    polys = shapely.polygons(np.concatenate([tri[:, :, :2], tri[:, :1, :2]], axis=1))
    merged = {g: shapely.union_all(polys[at]) for g, at in enumerate(planes) if len(at) > 2}
    parts, owner = shapely.get_parts(np.array(list(merged.values()), dtype=object), return_index=True)
    big = shapely.area(parts) > 1e-6
    owner = np.array(list(merged), dtype=np.int64)[owner[big]]
    # The bands' corners along a hip or ridge go: the line runs straight on. Then every face's triangles at once.
    cut = shapely.constrained_delaunay_triangles(shapely.simplify(parts[big], 0.002))
    cut, at = shapely.get_parts(cut, return_index=True)
    dist, idx = lookup.query(shapely.get_coordinates(cut).reshape(-1, 4, 2)[:, :3])
    new, of, off_corner = corners[idx], owner[at], dist.max(axis=1, initial=0.0) > 1e-3
    out: list[np.ndarray] = []
    for g, rows in enumerate(planes):
        mine = of == g if g in merged else None
        better = mine is not None and not off_corner[mine].any() and mine.sum() < len(rows)
        out.extend(new[mine] if better else tri[rows])
    return out


def _clean(g):
    if g is None or g.is_empty:
        return None
    parts = [q for q in (g.geoms if hasattr(g, "geoms") else [g]) if q.area > 1e-4]
    if not parts:
        return None
    return shapely.orient_polygons(shapely.MultiPolygon(parts) if len(parts) > 1 else parts[0], exterior_cw=False)


def _rings(g) -> list[np.ndarray]:
    out = []
    for part in (g.geoms if hasattr(g, "geoms") else [g]):
        for r in [part.exterior, *part.interiors]:
            xy = _drop_straight(np.asarray(r.coords)[:-1])
            if len(xy) >= 3:
                out.append(xy)
    return out


def _drop_straight(xy: np.ndarray, min_edge: float = 0.01, min_turn: float = 1e-3) -> np.ndarray:
    """The ring without repeated points and points where it runs straight on, which an offset adds and drops at
    will: they'd read as the outline changing shape."""
    for _ in range(3):
        if len(xy) < 4:
            return xy
        prev = xy - np.roll(xy, 1, axis=0)
        nxt = np.roll(xy, -1, axis=0) - xy
        lp, ln = np.linalg.norm(prev, axis=1), np.linalg.norm(nxt, axis=1)
        cross = np.abs(prev[:, 0] * nxt[:, 1] - prev[:, 1] * nxt[:, 0]) / np.maximum(lp * ln, 1e-12)
        keep = (lp > min_edge) & (cross > min_turn)
        if keep.all():
            return xy
        xy = xy[keep]
    return xy


def _mitres(ring: np.ndarray) -> np.ndarray:
    """Each vertex's motion per metre of inward offset (the interior is on each ring's left)."""
    prev = ring - np.roll(ring, 1, axis=0)
    nxt = np.roll(ring, -1, axis=0) - ring
    t1 = prev / np.linalg.norm(prev, axis=1, keepdims=True)
    t2 = nxt / np.linalg.norm(nxt, axis=1, keepdims=True)
    n1 = np.column_stack([-t1[:, 1], t1[:, 0]])
    n2 = np.column_stack([-t2[:, 1], t2[:, 0]])
    return (n1 + n2) / np.maximum(1.0 + (n1 * n2).sum(axis=1), 1e-3)[:, None]


_MITRES: dict = {}


def _mitres_cached(ring: np.ndarray) -> np.ndarray:
    key = (id(ring), len(ring))
    hit = _MITRES.get(key)
    if hit is None or hit[0] is not ring:
        if len(_MITRES) > 64:
            _MITRES.clear()
        hit = _MITRES[key] = (ring, _mitres(ring))
    return hit[1]


def _correspond(a: list[np.ndarray], a_d: float, b: list[np.ndarray], b_d: float) -> list[np.ndarray] | None:
    """For each ring of `a`, the indices of `b`'s vertices its vertices move to by `b_d`, in order; or None if the
    outline's shape changed between them."""
    if len(a) != len(b) or any(len(x) != len(y) for x, y in zip(sorted(a, key=len), sorted(b, key=len))):
        return None
    flat_b = np.concatenate(b)
    owner = np.concatenate([np.full(len(r), i) for i, r in enumerate(b)])
    out = []
    used = set()
    for ring in a:
        target = ring + _mitres_cached(ring) * (b_d - a_d)
        dist = np.linalg.norm(flat_b[None, :, :] - target[:, None, :], axis=2)
        j = dist.argmin(axis=1)
        if dist[np.arange(len(j)), j].max() > 0.02 + 0.02 * (b_d - a_d) or len(set(owner[j])) != 1:
            return None
        if any(int(x) in used for x in j):
            return None
        used.update(int(x) for x in j)
        out.append(j)
    if len(used) != len(flat_b):
        return None
    return out


def _matches(a, a_d, b, b_d) -> bool:
    return _correspond(a, a_d, b, b_d) is not None


def _band_quads(a, a_d, b, b_d, slope) -> list[np.ndarray]:
    if b_d <= a_d:
        return []
    corr = _correspond(a, a_d, b, b_d)
    if corr is None:
        return []
    flat_b = np.concatenate(b)
    faces = []
    for ring, idx in zip(a, corr):
        n = len(ring)
        for i in range(n):
            i1 = (i + 1) % n
            p0 = [*ring[i], a_d * slope]
            p1 = [*ring[i1], a_d * slope]
            q1 = [*flat_b[idx[i1]], b_d * slope]
            q0 = [*flat_b[idx[i]], b_d * slope]
            faces.append(np.array([p0, p1, q1]))
            faces.append(np.array([p0, q1, q0]))
    return faces


def _band_cdt(a_rings, a_d, b_geom, b_d, slope) -> list[np.ndarray]:
    """The band between two offsets whose shapes differ, triangulated as it stands: each vertex at its own offset's
    height."""
    if not a_rings:
        return []
    a_poly = _polygon_from_rings(a_rings)
    band = a_poly.difference(b_geom)
    if band.is_empty:
        return []
    b_bound = b_geom.boundary
    faces = []
    tris = shapely.get_coordinates(shapely.constrained_delaunay_triangles(band)).reshape(-1, 4, 2)[:, :3]
    on_b = shapely.distance(b_bound, shapely.points(tris.reshape(-1, 2))).reshape(-1, 3) < 1e-6
    h = np.where(on_b, b_d * slope, a_d * slope)
    return list(np.concatenate([tris, h[..., None]], axis=2))


def _polygon_from_rings(rings: list[np.ndarray]) -> shapely.Geometry:
    """The area the rings bound (counter-clockwise exteriors, clockwise holes)."""
    shells, holes = [], []
    for r in rings:
        (shells if shapely.LinearRing(r).is_ccw else holes).append(shapely.Polygon(r))
    g = shapely.unary_union(shells)
    if holes:
        g = g.difference(shapely.unary_union(holes))
    return g


def _cap(rings: list[np.ndarray], h: float) -> list[np.ndarray]:
    g = _polygon_from_rings(rings)
    if g.is_empty or g.area < 1e-4:
        return []
    return [np.column_stack([np.asarray(t.exterior.coords)[:3], np.full(3, h)])
            for t in shapely.constrained_delaunay_triangles(g).geoms]


def _hipped(roof, soffit, poly: shapely.Polygon, eave: float, p: Plan, ac) -> bool:
    """Draws the hipped roof and returns True; draws nothing and returns False where GEOS can't build it (a
    degenerate or self-touching footprint: "Unable to find a convex corner", 21 Dec 2026), for the caller to fall
    back on a flat roof."""
    slope = np.tan(p.pitch)
    try:
        outer = poly.buffer(p.overhang, join_style="mitre", mitre_limit=3.0) if p.overhang > 0 else poly
        outer = shapely.orient_polygons(outer, exterior_cw=False)
        faces = hipped_faces(outer, p.pitch, MAX_RISE_M + p.overhang * slope)
    except GEOSException:
        return False
    lo = eave - p.overhang * slope
    origin = np.floor(np.asarray(poly.bounds[:2]))
    if faces:
        _roof_faces(roof, np.array(faces) + [0.0, 0.0, lo], origin, ac)
    if p.overhang > 0:
        _soffit(soffit, outer, poly, lo, ac)
    return True


def split(meshes: list[Mesh]) -> list[Mesh]:
    """Keep every mesh under the vertex limit (buildings use unshared vertices per face)."""
    out = []
    for m in meshes:
        if len(m.positions) <= MAX_VERTICES:
            out.append(m)
            continue
        per = (MAX_VERTICES // 3) * 3
        tri_per = per // 3
        for i, start in enumerate(range(0, len(m.triangles), tri_per)):
            t = m.triangles[start:start + tri_per]
            used = np.unique(t)
            remap = np.full(len(m.positions), -1, dtype=np.int64)
            remap[used] = np.arange(len(used))
            out.append(Mesh(f"{m.name}_{i}", m.material, m.positions[used], m.normals[used], m.uvs[used], remap[t],
                            renderable=m.renderable))
    return out
