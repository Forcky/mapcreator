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
storey at the street, and a house a garage door where a driveway ends at it (`core.garage_doors`). The walls' lowest
storey has an invisible collider (`1WALL_BUILDINGS`), so cars stop at buildings; everything else is visual only. Meshes are
grouped by CHUNK_M cells, so AC leaves out what's off screen.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from functools import partial

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely import STRtree
from shapely.errors import GEOSException

from mapcreator.core import canopies, garage_doors, houses, over_streets, roof_panels
from mapcreator.core.in_parts import in_parts
from mapcreator.core.scene import MAX_VERTICES, Z_SIGN, LocalFrame, Mesh

# -- what a building is --------------------------------------------------------

KINDS = ("house", "shed", "commercial", "industrial", "civic", "apartments", "parking", "structure", "canopy", "unknown")

CANOPY = "canopy"  # an open roof on posts, not a building with walls (`core.canopies`)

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
                            "farm", "static_caravan", "cottage", "townhouse", "townhouses", "attached")},
    **{k: "shed" for k in ("shed", "garage", "garages", "barn", "farm_auxiliary", "stable", "cowshed",
                           "greenhouse", "boathouse", "hangar", "sty", "outbuilding")},
    **{k: "commercial" for k in ("commercial", "retail", "office", "supermarket", "hotel", "motel", "kiosk", "pub",
                                 "restaurant", "theatre", "cinema")},
    **{k: "industrial" for k in ("industrial", "warehouse", "factory", "manufacture", "storage_tank", "silo")},
    **{k: "civic" for k in ("school", "university", "college", "kindergarten", "church", "cathedral", "chapel",
                            "hospital", "public", "civic", "government", "fire_station", "library", "museum",
                            "sports_hall", "sports_centre", "stadium", "pavilion", "clubhouse", "community_centre",
                            "hall", "religious", "temple", "mosque", "synagogue", "healthcare", "police",
                            "train_station", "transportation")},
    **{k: "apartments" for k in ("apartments", "flats", "units", "dormitory", "residential")},
    "parking": "parking",  # a multi-storey car park
    **{k: CANOPY for k in ("roof", "canopy", "carport")},
    # A "service" building is a pump house or a substation, half of them under 50 m^2: no shopfront belongs on it.
    **{k: "structure" for k in ("ruins", "water_tower", "toilets", "bunker", "container", "grandstand", "service",
                                "utility", "substation")},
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
    fuel: bool = False  # a petrol station's canopy (`canopies.mark_fuel`)
    source: str = ""  # where the outline or its heights came from, if not the region's one source (`buildings_credits`)
    homes: int = 1  # how many houses side by side it is (`houses.rows`)
    # How far off the ground it starts, from the source: a footbridge between two offices. And which of its ground is open,
    # where a street goes through it (`over_streets.mark`).
    over_m: float | None = None
    over: shapely.Geometry | None = None
    room_m: float = over_streets.ROOM_M  # how high the way through is
    road: shapely.Geometry | None = None  # what lies under an open roof of the roads by it, for its posts to stand off them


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


def osm_kind(tags: dict, area: float) -> str:
    """Which of KINDS an OSM building is. A big "garage" with floors is a car park (one of seven in Perth, Dec 2026)."""
    said = str(tags.get("building", "")).strip().lower()
    if said in ("garage", "garages") and area >= CAR_PARK_M2 and (_number(tags.get("building:levels")) or 0) >= 2:
        return "parking"
    return OSM_KINDS.get(said, "unknown")


def from_osm_tags(poly: shapely.Polygon, tags: dict) -> Building:
    b = Building(poly, osm_kind(tags, poly.area))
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
    lowest = _number(tags.get("min_height")) if "ft" not in str(tags.get("min_height", "")) else None
    if lowest is None and (level := _number(tags.get("building:min_level"))):
        lowest = level * STOREY_M["commercial"]
    if lowest is not None and OVER_LEAST_M <= lowest <= 60.0 and lowest < (b.height or np.inf):
        b.over_m, b.osm = lowest, True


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
        kind = osm_kind(tags, polys[best].area)
        # A source that calls everything a building doesn't know an open roof: OSM's word for one is taken over it.
        open_roof = kind == CANOPY and best_area >= 0.6 * max(b.poly.area, polys[best].area)
        if b.kind == "unknown" and kind != CANOPY or open_roof:
            b.osm |= kind not in ("unknown", b.kind)
            b.kind = kind
        joined += (b.levels, b.height, b.roof, b.kind) != before
    return joined


# -- choosing the buildings ------------------------------------------------------

MIN_AREA_M2 = 6.0
MAX_AREA_M2 = 40_000.0  # a whole CBD block or a shopping centre; past it, an outline that isn't one building
COVERAGE_M = 50.0
SIMPLIFY_M = 0.3
CUT_CLEAR_M = SIMPLIFY_M + 0.1  # a cut front this far back stays clear once it's simplified
CUT_LEAST_M2 = 30.0


def select(buildings: list[Building], centre_xy: np.ndarray, road_clear: shapely.Geometry,
           reach: float) -> list[Building]:
    """The buildings to draw: within `reach` of the centreline, clear of the road or over it, of a plausible size. Each takes
    its block's `coverage`, counted over every footprint given (those beyond the reach too)."""
    line = shapely.LineString(centre_xy)
    shapely.prepare([line, road_clear])
    everything = np.array([b.poly for b in buildings], dtype=object)
    area = shapely.area(everything)
    own = np.flatnonzero((area >= MIN_AREA_M2) & (area <= MAX_AREA_M2))
    own = own[shapely.dwithin(line, everything[own], reach)]
    own = own[~shapely.intersects(road_clear, over_streets.on_the_ground([buildings[k] for k in own.tolist()]))]
    simple = shapely.orient_polygons(shapely.simplify(everything[own], SIMPLIFY_M), exterior_cw=False)
    ok = ~shapely.is_empty(simple) & (shapely.get_type_id(simple) == shapely.GeometryType.POLYGON)
    own, simple = own[ok], simple[ok]
    coverage = _coverage(everything, area, own, shapely.centroid(simple))
    return [replace(b := buildings[k], poly=p, coverage=c, over=b.over and over_streets.within(b.over, b.poly, p))
            for k, p, c in zip(own.tolist(), simple, coverage.tolist())]


def cut_back(buildings: list[Building], road_clear: shapely.Geometry) -> list[Building]:
    """The buildings with whatever of them stands in `road_clear` taken off: for a street circuit, whose road runs right
    along the fronts, and through a tunnel under some. `select` would leave them out whole, and half the street with
    them. One the road parts is two. A piece under CUT_LEAST_M2 isn't kept."""
    out, polys = [], np.array([b.poly for b in buildings], dtype=object)
    shapely.prepare(road_clear)
    met = shapely.intersects(road_clear, polys)
    clear = shapely.buffer(road_clear, CUT_CLEAR_M)
    for b, hit in zip(buildings, met.tolist()):
        if not hit:
            out.append(b)
            continue
        left = shapely.get_parts(shapely.difference(shapely.make_valid(b.poly), clear))
        out += [replace(b, poly=p) for p in left if p.geom_type == "Polygon" and p.area >= CUT_LEAST_M2]
    return out


def _coverage(everything: np.ndarray, area: np.ndarray, own: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """The share of the ground within COVERAGE_M of each `centre` that's under `everything`'s footprints. The building's
    own footprint (`own`, its index) is left out of both sides: a school or hospital alone in a suburb would otherwise
    cover its own disc and count as CBD."""
    if not len(own):
        return np.zeros(0)
    discs = shapely.buffer(centre, COVERAGE_M, quad_segs=8)
    at, of = STRtree(everything).query(discs, predicate="intersects")
    others = of != own[at]
    at, of = at[others], of[others]
    shapely.prepare(discs)
    inside = area[of]
    cut = ~shapely.contains(discs[at], everything[of])
    inside[cut] = shapely.area(in_parts(shapely.intersection, discs[at[cut]], everything[of[cut]]))
    ground = (shapely.Point(0, 0).buffer(COVERAGE_M, quad_segs=8).area
              - shapely.area(shapely.intersection(discs, everything[own])))
    under = np.bincount(at, weights=inside, minlength=len(own))
    return np.minimum(under / np.maximum(ground, 1.0), 1.0)


# -- what to draw ----------------------------------------------------------------

# theLIST's footprints, Dec 2026: the middle half of Hobart's CBD buildings (GPO to Liverpool St) have 0.44-0.60 of the
# ground within COVERAGE_M under roofs, North Hobart's (terraces and the Elizabeth St shops) 0.23-0.35.
CBD_COVERAGE = 0.42
RURAL_COVERAGE = 0.10  # and under this a building stands in the country
STOREY_M = {"house": 3.0, "apartments": 3.0, "shed": 3.0, "commercial": 3.6, "civic": 3.8, "industrial": 3.6,
            "parking": 2.9, "structure": 3.0, "unknown": 3.2}
TALL_LEVELS, TALL_TOP_M = 4, 16.0  # an outline of unknown kind with this many storeys, or this high, is no shed or house
FLOORS_LEAST = 3  # a works or a warehouse with this many storeys isn't one tall hall
CAR_PARK_M2 = 400.0  # a "car park" smaller than this is somebody's garage
GROUND_EXTRA_M = 0.8  # a shop's or office's ground storey is taller than the rest
SINK_M = 0.4
PARAPET_M = 0.9
OVERHANG_M = 0.45
MAX_RISE_M = 4.5
HOUSE_PITCH_DEG = (20.0, 27.0)
SHED_PITCH_DEG = (8.0, 14.0)
BARN_WIDTH_M = 12.0  # a business in the country in a rectangle wider than this trades from a shed; a motel is narrower
FACTORY_PITCH_DEG = 6.0
HOUSE_EAVE_M, HOUSE_TOP_M = 11.0, 14.0  # eaves and ridge of three storeys, the most drawn with a house's walls and roof
HOUSE_WIDTH_M = 20.0  # a footprint whose inscribed width is past this isn't a house's roof
MAX_STOREYS_GUESSED = 8

# Wall looks: (material, the kinds they suit). Ground storeys of shops and offices take SHOPFRONT.
HOUSE_WALLS = ("weatherboard", "brick_red", "brick_cream", "render")
HOUSE_WALL_P = (0.35, 0.35, 0.15, 0.15)
HOUSE_LOOKS = HOUSE_WALLS + houses.WALLS  # and other countries'
SHED_WALLS = ("shed_zincalume", "shed_green", "shed_cream")
OFFICE_WALLS = ("office_glass", "office_render", "office_brick", "office_sandstone")
OFFICE_WALL_P = {"city": (0.3, 0.3, 0.25, 0.15), "town": (0.1, 0.4, 0.35, 0.15), "country": (0.0, 0.45, 0.4, 0.15)}
SHOPFRONT = "shopfront"
FACTORY_WALLS = ("shed_zincalume", "tiltpanel")
CAR_PARK_WALL = "carpark"
OWN_FOOT = SHED_WALLS + FACTORY_WALLS + (CAR_PARK_WALL,)  # no brick base on a slope: their texture's foot goes down
HOUSE_ROOFS = ("tiles_terracotta", "tiles_charcoal", "zincalume", "red", "green", "charcoal")
HOUSE_ROOF_P = (0.18, 0.17, 0.2, 0.15, 0.1, 0.2)
SHED_ROOFS = ("zincalume", "red", "green", "charcoal")
SHED_ROOF_P = (0.55, 0.15, 0.15, 0.15)
FLAT_ROOF = "membrane"
GARAGE_DOOR = "garage_door"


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
    base: str = "base_brick"  # what it stands on, on a slope, but for `houses.WALLS`, which run down to the ground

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
    return float(_widths(np.array([poly], dtype=object))[0])


def _widths(polys: np.ndarray) -> np.ndarray:
    try:
        return 2.0 * shapely.length(shapely.maximum_inscribed_circle(polys, 0.25))
    except Exception:  # noqa: BLE001 - only an estimate
        if len(polys) > 1:
            return np.concatenate([_widths(polys[k:k + 1]) for k in range(len(polys))])
        return np.array([min(_rect(polys[0])[1])], float)


MEASURED_SHED_M2 = 60.0
MEASURED_TALL_M = 9.0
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
    rural = b.coverage < RURAL_COVERAGE
    if rural and rect_like and slope < MEASURED_SHED_PITCH_DEG:
        return "shed"
    if area < 300 or (area <= 700 and width <= MEASURED_HOUSE_WIDTH_M and b.eave < 6.5 and slope >= 10.0):
        return "house"
    return "shed" if rural else "commercial"


# What a footprint nobody named and nobody measured is. theLIST types every building: of 95,000 of its footprints along
# our Tasmanian roads (Dec 2026), outside the city's blocks, 88% of those under 60 m^2 are sheds, 95% of those of 100 to
# 400 m^2 houses, and 54% of 400 to 500 m^2 if they aren't rectangles. A bigger one is a shop, a school, a hall or a works,
# but alone in the country it's a house still, up to 700 m^2 (59%). OSM's named ones on the mainland say the same.
SHED_M2 = 60.0
LONE_SHED_M2 = 100.0  # with next to nothing near it: 46% sheds, 31% houses
HOUSE_M2 = {True: 400.0, False: 500.0}  # by whether it's a rectangle
LONE_HOUSE_M2 = 700.0
LONE_COVERAGE = 0.02


def guessed_kind(b: Building, rect_like: bool, shed_m2: float = SHED_M2) -> str:
    """What an outline nobody named or measured is, from its size, its shape and how built-up its surroundings are, and
    where it's tall enough to say, its height."""
    area, lone = b.poly.area, b.coverage < LONE_COVERAGE
    if (b.levels or 0) >= TALL_LEVELS or b.coverage >= RURAL_COVERAGE and (b.height or 0) >= TALL_TOP_M:
        # Nine storeys on Canberra's Northbourne Avenue were a green tin shed (Dec 2026).
        return "commercial" if b.coverage >= CBD_COVERAGE or area >= 2500 else "apartments"
    if area < (LONE_SHED_M2 if lone else shed_m2):
        return "shed"
    if b.coverage >= CBD_COVERAGE:
        return "commercial"
    if area < (LONE_HOUSE_M2 if lone and not rect_like else HOUSE_M2[rect_like]):
        return "house"
    if b.coverage >= RURAL_COVERAGE:
        return "commercial"
    return "shed" if rect_like else "civic"  # a farm's or a works' shed; a school, a hall, a winery


def plan(b: Building, rng: np.random.Generator, style: houses.Houses | None = None) -> Plan:
    """How one building is drawn. Takes exactly DRAWS draws from `rng`, whatever it draws, so a building left out
    still takes them and every other one is as it would be (`building_meshes`). `style`: how houses look in a country
    that has its own."""
    u = rng.random(DRAWS)
    kind, area = b.kind, b.poly.area
    rc, sides, fill = _rect(b.poly)
    width = _width(b.poly)
    rect_like = fill > 0.88
    if kind == "unknown" and b.eave is not None:
        kind = measured_kind(b, width, rect_like)
    if kind == "unknown":
        kind = guessed_kind(b, rect_like, style.least_m2 if style else SHED_M2)
    rural = b.coverage < RURAL_COVERAGE
    if kind == "commercial" and rural and rect_like and width > BARN_WIDTH_M and b.levels is b.height is None:
        kind = "industrial"  # a packing shed or a depot, not a row of shops
    if kind in ("structure", CANOPY) or kind == "parking" and area < CAR_PARK_M2:
        kind = "shed"
    wide = HOUSE_WIDTH_M if b.eave is None else MEASURED_HOUSE_WIDTH_M
    if kind == "house" and (width > wide or area > 700 and b.homes == 1):
        kind = "apartments" if area < 2500 else "commercial"
    if b.levels is not None:
        tall = b.levels > 3
    else:  # by its height, where that's known
        tall = b.eave > HOUSE_EAVE_M if b.eave is not None else b.height is not None and b.height > HOUSE_TOP_M
    if tall and kind == "house" and b.kind != "house":
        kind = "apartments"
    if kind == "industrial" and (b.levels or 0) >= FLOORS_LEAST:
        kind = "civic"  # an old wool store or a block of storage units: floors with windows, not a hall
    dense = b.coverage >= CBD_COVERAGE

    storey_m = houses.STOREY_M if style and kind in ("house", "apartments") else STOREY_M.get(kind, 3.2)
    ground_m = storey_m
    # Storeys: the source's, else guessed from the kind and how built-up the block is.
    if b.levels is not None:
        storeys = int(max(1, round(b.levels)))
    elif kind == "house" and style is not None:
        storeys = 2 if b.homes > 1 or area >= style.two_from_m2 and u[0] < style.two_floors else 1
    elif kind in ("house",):
        storeys = 2 if (area > 160 and u[0] < 0.22) or (dense and u[0] < 0.5) else 1
    elif kind == "shed":
        storeys = 1
    elif kind == "industrial":
        storeys = 1
    elif kind == "parking":
        storeys = 2 + int(u[1] * 3)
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
    if kind in ("shed", "industrial") and storeys > 1:  # floors inside one hall, not halls on top of each other
        storey_m = ground_m = max(ground_m, STOREY_M[kind] * storeys)
        storeys = 1
    if kind in ("commercial", "civic") or (kind == "apartments" and dense):
        ground_m = storey_m + GROUND_EXTRA_M

    # Roof.
    house_like = kind in ("house", "shed") or (kind == "apartments" and storeys <= 3 and not tall and width <= HOUSE_WIDTH_M)
    roof = b.roof
    slope = None if b.eave is None else measured_pitch(b, width)
    if roof is None and slope is not None and slope < MEASURED_FLAT and (house_like or kind == "industrial"):
        roof = "flat"
    if roof is None:
        if kind == "shed":
            roof = "gable" if rect_like else "hip"
        elif house_like and style and u[2] >= 1.0 - style.flat:
            roof = "flat"
        elif house_like:
            gabled = style.gabled * (1.0 - style.flat) if style else 0.45
            roof = "gable" if rect_like and min(sides) <= 14.0 and u[2] < gabled else "hip"
        elif kind == "industrial" and rect_like and min(sides) <= 45.0:
            roof = "gable"
        elif kind in ("commercial", "civic") and not dense and storeys <= 2 and width <= 14.0:
            roof = "gable" if rect_like and u[2] < 0.5 else "hip"
        else:
            roof = "flat"
    if roof == "gable" and not rect_like or b.homes > 1 and roof != "flat":
        roof = "gable" if b.homes > 1 else "hip"
    if kind == "shed":
        pitch = np.radians(SHED_PITCH_DEG[0] + (SHED_PITCH_DEG[1] - SHED_PITCH_DEG[0]) * u[3])
    elif kind == "industrial":
        pitch = np.radians(FACTORY_PITCH_DEG)
    else:
        pitch = np.radians(HOUSE_PITCH_DEG[0] + (HOUSE_PITCH_DEG[1] - HOUSE_PITCH_DEG[0]) * u[3])
    if style and house_like and kind != "shed":
        pitch = np.radians(style.pitch_deg[0] + (style.pitch_deg[1] - style.pitch_deg[0]) * u[3])
    if slope is not None:
        pitch = float(np.clip(slope, *MEASURED_PITCH))
    overhang = 0.0 if roof == "flat" else (OVERHANG_M if kind != "industrial" else 0.25)
    if style and overhang == OVERHANG_M:
        overhang = style.overhang_m
    if kind == "shed":
        overhang = 0.15
    parapet = PARAPET_M if roof == "flat" else 0.0
    if roof == "flat" and kind in ("house", "shed") and not (style and style.flat and kind == "house"):
        parapet = 0.3

    # Materials.
    own = houses.alike(b.poly, u[4:6]) if style else u[4:6]
    if style and kind in ("house", "apartments") and house_like:
        wall, _, street_wall = houses.pick(own[0], style.walls).partition("/")
        street_wall = street_wall or wall
        wall = street_wall if area > houses.TWO_WALLS_MOST_M2 else wall
    elif kind in ("house", "apartments") and house_like:
        wall = HOUSE_WALLS[_pick(u[4], HOUSE_WALL_P)]
        street_wall = wall
    elif kind == "shed":
        wall = street_wall = SHED_WALLS[_pick(u[4], (0.6, 0.2, 0.2))]
    elif kind == "industrial":
        wall = street_wall = FACTORY_WALLS[int(u[4] < 0.5)]
    elif kind == "parking":
        wall = street_wall = CAR_PARK_WALL
    else:
        wall = (houses.pick(u[4], style.offices) if style and style.offices else
                OFFICE_WALLS[_pick(u[4], OFFICE_WALL_P["city" if dense else "country" if rural else "town"])])
        street_wall = SHOPFRONT if kind == "commercial" or dense else wall
    if roof == "flat":
        roof_material = FLAT_ROOF if parapet >= PARAPET_M else "zincalume"
    elif kind in ("shed", "industrial"):
        roof_material = SHED_ROOFS[_pick(u[5], SHED_ROOF_P)]
    else:
        roof_material = houses.pick(own[1], style.roofs) if style else HOUSE_ROOFS[_pick(u[5], HOUSE_ROOF_P)]

    p = Plan(storeys, storey_m, ground_m, roof, float(pitch), overhang, parapet, wall, street_wall, roof_material,
             **({"base": style.base} if style else {}))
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
OVER_LEAST_M = 2.4  # nothing hangs lower over the ground than this
MAX_STOREY_M = 3.3  # a house's storey; more wall than its storeys take is the stumps under it
MAX_RAISED_M = 2.6


def fit_eave(p: Plan, b: Building, eave: float) -> None:
    """Fit a plan's storeys to measured eaves, `eave` above the floor: a house on stumps gets its floor raised, a shed
    one tall wall, anything else as many storeys as fit, stretched or squeezed to it."""
    eave = max(eave, MIN_WALL_M)
    p.raised = 0.0
    if p.wall in HOUSE_LOOKS:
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
    roof_panels.MATERIAL: roof_panels.KN5_PROPERTIES,
}


def materials_used(meshes: list[Mesh]) -> list[str]:
    """The scene materials the building meshes use: `wall_<look>`, `roof_<look>`, `soffit`, `parapet`, and the open roofs'
    own (`canopies.MATERIAL` and `canopies.LIGHT`)."""
    return sorted({m.material for m in meshes if m.name.startswith("BUILDING_")})


def texture(material: str):
    """The texture for a scene material `materials_used` names (`core.facades`)."""
    from mapcreator.core import facades

    if material == roof_panels.MATERIAL:
        return roof_panels.texture()
    if material in (canopies.MATERIAL, canopies.LIGHT):
        return canopies.texture() if material == canopies.MATERIAL else canopies.light_texture()
    look = material.removeprefix("roof_").removeprefix("wall_")
    return facades.draw(look, BAY_M.get(look.removeprefix("plain_"), ROOF_TILE_M))


# -- meshes --------------------------------------------------------------------

CHUNK_M = 500.0
COLLIDER_M = 4.0  # the collider reaches this far above the highest ground under the walls
# Only buildings this close to the centreline get a collider: a car leaving the road reaches no further (trees' trunk
# colliders stop 20 m past the edge), and a collider round every building out to 600 m was most of the physics mesh.
COLLIDER_REACH_M = 60.0
GROUND_STEP_M = 2.0
SOLAR_MOST_M2 = 500.0  # what the mapped ones were measured up to
BAY_M = {"weatherboard": 4.5, "brick_red": 4.5, "brick_cream": 4.5, "render": 4.5, "shed_zincalume": 4.0,
         "shed_green": 4.0, "shed_cream": 4.0, "tiltpanel": 6.0, "office_glass": 3.0, "office_render": 3.6,
         "office_brick": 3.6, "office_sandstone": 3.6, "shopfront": 5.0, "carpark": 8.0,
         "base_brick": 2.4, "base_render": 2.4, **dict.fromkeys(houses.WALLS, houses.BAY_M)}
ROOF_TILE_M = 4.0
PLINTH_V = (0.97, 1.0)  # the texture's plain band at its foot, for a wall's part below the floor
BASE = "base_brick"  # what a shop, an office or an Australian house on a slope stands on (`Plan.base`)
BASE_COURSES_M = 24 * 0.086  # a base's texture's height, BAY_M wide
BASE_FROM_M = 0.6  # a shop's or an office's lower base has the band
FRONT_M = 25.0  # a shop or office this near the route has its floor at the street...
FRONT_DEEP_M = 2.0  # ...read along the walls no further back than this from its nearest...
SUNK_M = 2.5  # ...but no further below the highest ground round it, or
WALL_LEFT_M = 1.0  # as far as leaves this much of its walls above that ground: a street cut into a hill
LOWER_CLEAR_M = 0.2  # a storey under the floor of a house on a slope starts this far above the ground
SHORT_WALL = 0.6  # of a bay: no window fits on less
GABLE_V = (0.0, 0.06)  # and above them, for a gable end and a parapet
# Stretched over a gable, that band is a smear of bricks a metre tall, and the side margin on a short wall bricks four
# times as long: these looks have a texture with no window instead.
PLAIN = ("weatherboard", "brick_red", "brick_cream", "render", "office_brick", "office_sandstone", "office_render",
         "carpark", *houses.WALLS)


class _Builder:
    """Faces for one mesh: walls corner by corner, and roofs' many triangles at once, in the order they come. The corners go
    into arrays SETTLE at a time: as Python's numbers they take five times the room, which for the buildings along 54 km
    of London was 2 GB (Dec 2026)."""

    SETTLE = 256

    def __init__(self) -> None:
        self.pos: list = []
        self.nrm: list = []
        self.uv: list = []
        self.tri: list = []
        self.count = 0
        self.done: list[tuple[np.ndarray, ...]] = []  # what's already in arrays, before the lists' faces

    def quad(self, a, b, c, d, normal, uvs) -> None:
        self.pos.extend([a, b, c, d])
        self.nrm.extend([normal] * 4)
        self.uv.extend(uvs)
        i = self.count
        self.tri.extend([[i, i + 1, i + 2], [i, i + 2, i + 3]])
        self.count += 4
        if len(self.pos) >= self.SETTLE:
            self._settle()

    def triangle(self, a, b, c, normal, uvs) -> None:
        self.pos.extend([a, b, c])
        self.nrm.extend([normal] * 3)
        self.uv.extend(uvs)
        i = self.count
        self.tri.append([i, i + 1, i + 2])
        self.count += 3
        if len(self.pos) >= self.SETTLE:
            self._settle()

    def triangles(self, pos: np.ndarray, normals: np.ndarray, uvs: np.ndarray) -> None:
        """Many at once: corners (n, 3, 3), a normal each (n, 3), and UVs (n, 3, 2)."""
        n = len(pos)
        self._settle()
        self.done.append((pos.reshape(-1, 3), np.repeat(normals, 3, axis=0), uvs.reshape(-1, 2),
                          self.count + np.arange(3 * n).reshape(-1, 3)))
        self.count += 3 * n

    def _settle(self) -> None:
        if self.pos:
            self.done.append((np.array(self.pos, dtype=float), np.array(self.nrm, dtype=float),
                              np.array(self.uv, dtype=float), np.array(self.tri, dtype=np.int64)))
            self.pos, self.nrm, self.uv, self.tri = [], [], [], []

    def mesh(self, name: str, material: str, renderable: bool = True, last: bool = False) -> Mesh:
        """The faces as a mesh. `last`: the builder lets go of them, for one with a city's worth. Without it another
        mesh can be made of the same faces, such as a wall's collider."""
        self._settle()
        pos, nrm, uv, tri = (np.concatenate(part) for part in zip(*self.done))
        if last:
            self.done = []
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        p0, p1, p2 = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
        flip = (np.cross(p1 - p0, p2 - p0) * nrm[tri].mean(axis=1)).sum(axis=1) < 0
        tri[flip] = tri[flip][:, [0, 2, 1]]
        # One vertex where faces in one plane meet (a roof face's triangles share position, normal and UV).
        rows = np.round(np.column_stack([pos * 1000, nrm * 1000, uv * 1000])).astype(np.int64)
        _, first, inverse = np.unique(rows, axis=0, return_index=True, return_inverse=True)
        tri = inverse.ravel()[tri]
        return Mesh(name, material, pos[first].astype(np.float32), nrm[first].astype(np.float32),
                    uv[first].astype(np.float32), tri, renderable=renderable)


def building_meshes(buildings: list[Building], dem_sample, frame: LocalFrame, rng: np.random.Generator,
                    keep: np.ndarray | None = None, summary: dict | None = None,
                    centre_xy: np.ndarray | None = None, drawn_ground=None, boards: list | tuple = (),
                    doors: dict | None = None, solar: float = 0.0, style: houses.Houses | None = None) -> list[Mesh]:
    """Walls, roofs and colliders for the buildings. Those `keep` marks False aren't built, but take their random
    draws all the same, so every other building (and everything drawn from `rng` after them) is as it would be. Given
    the centreline (`centre_xy`), only buildings within COLLIDER_REACH_M of it get a collider; else all do.
    `drawn_ground`: a sampler of the ground as drawn beside the road (`street_ground`), where it isn't the elevation
    model's: floors stand above that too. `boards`: petrol stations' price boards (`canopies.price_boards`). `doors`:
    the buildings' garage doors (`garage_doors.fit`). `solar`: the share of houses with solar panels on the roof
    (`roof_panels.share`). `style`: how houses look in a country that has its own (`core.houses`)."""
    near = line = None
    if centre_xy is not None and len(buildings):
        xy = np.asarray(centre_xy)[:, :2]
        line = shapely.LineString(xy)
        shapely.prepare(line)
        near = shapely.dwithin(line, [b.poly for b in buildings], COLLIDER_REACH_M)
        stretches = STRtree(shapely.linestrings(np.stack([xy[:-1], xy[1:]], axis=1)))
    groups: dict[tuple, _Builder] = {}
    collider = _Builder()
    counts = {"roof": {"hip": 0, "gable": 0, "flat": 0}, "roof_fallback": 0, "roof_skipped": 0,
              "storeys_from_source": 0, "storeys_guessed": 0, "measured": 0, "max_storeys": 0, "kinds": {},
              "open_roofs": 0, "fuel_canopies": 0, "pumps": 0, "price_boards": 0, "garage_doors": 0, "over_streets": 0,
              "solar_houses": 0, "solar_arrays": 0}

    def ac(e, n, h):
        """`frame.to_ac`, but as three values: called for every corner, and making an array each time was slow."""
        return e - frame.e0, h - frame.h0, Z_SIGN * (n - frame.n0)

    def ac_dir(de, dn, dh):
        return np.array([de, dh, -dn], dtype=float)

    plans = [plan(b, rng, style) for b in buildings]
    built = np.arange(len(buildings)) if keep is None else np.flatnonzero(keep)
    polys = np.array([buildings[k].poly for k in built.tolist()], dtype=object)
    # The ground along the walls, not only at the corners: a long wall over a hump or a dip would otherwise sink into it
    # or stand off it.
    points, of = shapely.get_coordinates(shapely.segmentize(shapely.get_exterior_ring(polys), GROUND_STEP_M),
                                         return_index=True)
    under = dem_sample(points[:, 0], points[:, 1]) if len(built) else np.zeros(0)
    above = under
    if drawn_ground is not None and len(built):
        above = np.fmax(under, drawn_ground(points[:, 0], points[:, 1]))
    cuts = np.cumsum(np.bincount(of, minlength=len(built)))[:-1]
    hipped = [k for k in built.tolist() if plans[k].roof == "hip"]
    roofs = dict(zip(hipped, hips([buildings[k].poly for k in hipped], [plans[k].pitch for k in hipped],
                                  [plans[k].overhang for k in hipped])))
    walled = [k for k in built.tolist() if buildings[k].kind != CANOPY]
    walls = STRtree([buildings[k].poly for k in walled])

    def heights(e, n):
        """The elevation model's ground at some points, and that as drawn: for what stands under an open roof."""
        low = dem_sample(e, n)
        return low, low if drawn_ground is None else np.fmax(low, drawn_ground(e, n))

    def grouped(e: float, n: float):
        """The builders for what stands at a place: a kind of face and its material to one mesh a cell."""
        cell = (int(np.floor((e - frame.e0) / CHUNK_M)), int(np.floor((n - frame.n0) / CHUNK_M)))

        def group(kind: str, material: str) -> _Builder:
            key = (kind, ("roof_" if kind == "roof" else "wall_" if kind in ("wall", "over") else "") + material, cell)
            if key not in groups:
                groups[key] = _Builder()
            return groups[key]

        return group

    for k, along, ground, shown in zip(built.tolist(), *(np.split(x, cuts) for x in (points, under, above))):
        b, p = buildings[k], plans[k]
        ring = np.asarray(b.poly.exterior.coords)[:-1]
        if not np.isfinite(ground).any():
            continue
        c = b.poly.centroid
        group = grouped(c.x, c.y)
        counts["roof"][p.roof] += 1
        counts["storeys_from_source" if b.levels is not None or b.height is not None else "storeys_guessed"] += 1
        counts["measured"] += b.eave is not None
        counts["kinds"][b.kind] = counts["kinds"].get(b.kind, 0) + 1
        base = float(np.nanmin(ground)) - SINK_M
        floor = float(np.nanmax(shown))
        if b.kind == CANOPY:
            draw = canopies.Drawer(group, collider if near is None or near[k] else None, heights, ac, ac_dir)
            beside = [walled[j] for j in np.sort(walls.query(b.poly, "dwithin", canopies.TOUCHING_M)).tolist()]
            shop = any(plans[j].ground_m > plans[j].storey_m for j in beside)  # or offices, or a public building
            _open_roof(b, p, floor, [buildings[j].poly for j in beside], shop, roofs.get(k), draw, counts)
            continue
        if line is not None and p.ground_m > p.storey_m:
            floor = _street_floor(along, shown, floor, stretches, b.eave if b.eave is not None else p.eave_m)
        if b.eave is not None:
            # Measured from the ground under the middle; the floor is at the highest ground round the walls, or a shop's
            # at the street.
            middle = float(np.ravel(dem_sample(np.array([c.x]), np.array([c.y])))[0])
            if np.isfinite(middle):
                fit_eave(p, b, b.eave - (floor - middle))
        counts["max_storeys"] = max(counts["max_storeys"], p.storeys)
        eave, down, beside = floor + p.eave_m, list(_edges(ring)), []
        if b.over is not None:
            (down, up), beside = over_streets.parted(ring, b.over), over_streets.sides(b.poly, b.over)
            under = _underside(b, heights)
            eave = max(eave, under + STOREY_M["unknown"])
            _over_street(b, up, beside, base, under, eave, p, group, ac, ac_dir)
            counts["over_streets"] += 1
        counts["garage_doors"] += _walls(down, base, floor + p.raised, eave, p, group, ac, ac_dir, along, shown,
                                         (doors or {}).get(k))
        if near is None or near[k]:
            _collider(down + beside, base, min(eave, floor + COLLIDER_M), collider, ac, ac_dir)
        roof, slopes = group("roof", p.roof_material), None
        if p.roof == "flat":
            _flat_or_none(roof, b.poly, eave, ac, counts)
            if p.parapet > 0:
                _parapet(ring, eave, eave + p.parapet, p, group, ac, ac_dir)
        elif p.roof == "gable":
            try:
                slopes = _gable(roof, group("wall", _plain(p.wall)), group("soffit", "soffit"), b.poly, eave, p, ac, ac_dir)
            except GEOSException:
                counts["roof_fallback"] += 1
                _flat_or_none(roof, b.poly, eave, ac, counts)
        elif roofs[k] is not None:
            slopes = _hipped(roof, group("soffit", "soffit"), b.poly, roofs[k], eave, p, ac)
        else:
            counts["roof_fallback"] += 1  # a footprint GEOS can't skeletonise gets a flat roof, not a failed build
            _flat_or_none(roof, b.poly, eave, ac, counts)
        if style is not None and slopes is not None and p.wall in houses.WALLS:
            counts["chimneys"] = counts.get("chimneys", 0) + houses.chimneys(
                slopes, b.homes, style.chimneys, b.poly, p.wall, houses.STOREY_M, group, ac, ac_dir)
        if solar > 0 and slopes is not None and _may_have_solar(b, p) and (
                line is None or shapely.dwithin(line, b.poly, roof_panels.WITHIN_M)):
            drawn = roof_panels.draws(b.poly)
            made = roof_panels.draw(group("solar", roof_panels.MATERIAL), slopes, drawn, ac, ac_dir) if drawn[0] < solar else 0
            counts["solar_houses"] += made > 0
            counts["solar_arrays"] += made
    for board in boards:
        counts["price_boards"] += canopies.draw_board(
            canopies.Drawer(grouped(*board[0]), collider, heights, ac, ac_dir), board)
    out = []
    if collider.count:
        out.append(collider.mesh("1WALL_BUILDINGS", "walls", renderable=False, last=True))  # solid: cars stop at buildings
    names = {"wall": "BUILDING_WALL", "over": "BUILDING_OVER", "roof": "BUILDING_ROOF", "soffit": "BUILDING_SOFFIT", "canopy": "BUILDING_OPEN",
             "light": "BUILDING_LIGHT", "solar": "BUILDING_SOLAR"}
    for (kind, material, cell), g in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        if g.count:
            short = material.removeprefix("roof_").removeprefix("wall_").upper()
            out.append(g.mesh(f"{names[kind]}_{short}_{_cell_name(cell)}", material, last=True))
    if summary is not None:
        summary.update(counts)
    return split(out)


def _street_floor(along: np.ndarray, shown: np.ndarray, floor: float, stretches: STRtree,
                  eave_m: float = 0.0) -> float:
    """The floor of a building with a shop's or an office's front beside the route: the street's height at its front, not
    the highest ground round it (`floor`), which is often out the back. On a flat street in Geelong the shop windows
    stood on a brick base a metre high for it. The ground then hides the foot of the walls behind: SUNK_M
    of it, or more of walls (`eave_m` high) that still show WALL_LEFT_M there.
    `stretches`: the route's, from each of its points to the next. A town has thousands of shops, few of them near it."""
    (at, _), off = stretches.query_nearest(shapely.points(along), max_distance=FRONT_M + FRONT_DEEP_M,
                                           return_distance=True, all_matches=False)
    if not len(off) or off.min() > FRONT_M:
        return floor
    front = shown[at[off <= off.min() + FRONT_DEEP_M]]
    return max(float(np.nanmax(front)), floor - max(SUNK_M, eave_m - WALL_LEFT_M)) if np.isfinite(front).any() else floor


def _open_roof(b: Building, p: Plan, floor: float, touching: list, shop: bool, hip: Hip | None, draw: canopies.Drawer,
               counts: dict) -> None:
    """A roof with no walls under it (`core.canopies`): a petrol station's canopy or an awning as a flat deck, any other
    with the roof a shed of its shape has. One that's mostly over a building is that building's own: not drawn again.
    `touching`: the outlines of the buildings it's against, and `shop` whether one of them has a street storey."""
    over = shapely.union_all(touching) if touching else None
    if over is not None and shapely.area(shapely.intersection(over, b.poly)) > 0.5 * b.poly.area:
        return
    clear = canopies.clear_height(b, over is not None)
    under = floor + clear
    counts["open_roofs"] += 1
    if b.fuel or over is not None or p.roof == "flat":
        top = under + (canopies.FUEL_DECK_M if b.fuel else canopies.DECK_M)
        colour = canopies.scheme(b.poly)
        draw.edge(b.poly, under, top, f"edge_{colour}" if b.fuel else "deck")
        _flat_or_none(draw.group("roof", "zincalume"), b.poly, top, draw.ac, counts)
    else:
        q = canopies.without(p, clear)
        try:
            if p.roof == "gable":
                _gable(draw.group("roof", p.roof_material), draw.group("wall", _plain(p.wall)), draw.group("soffit", "soffit"),
                       b.poly, under, q, draw.ac, draw.ac_dir)
            elif hip is not None:
                _hipped(draw.group("roof", p.roof_material), draw.group("soffit", "soffit"), b.poly, hip, under, q, draw.ac)
            else:
                _flat_or_none(draw.group("roof", p.roof_material), b.poly, under, draw.ac, counts)
        except GEOSException:
            counts["roof_fallback"] += 1
            _flat_or_none(draw.group("roof", p.roof_material), b.poly, under, draw.ac, counts)
    ceiling = _corners(shapely.constrained_delaunay_triangles(b.poly))
    _level(draw.group("soffit", "soffit"), ceiling, under, -1.0, (ceiling - np.floor(b.poly.bounds[:2])) / 4, draw.ac)
    if b.fuel:
        counts["fuel_canopies"] += 1
        counts["pumps"] += draw.pumps(b.poly, under, colour)
        return
    size = canopies.BIG_POST_M if b.poly.area > canopies.BIG_M2 else canopies.POST_M
    for at in canopies.off_the_road(canopies.posts(b, over, shop), b.road, over is not None):
        draw.post(at, size, under)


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
    if length < SHORT_WALL * bay:
        return 0.0, 0.15 * length / (SHORT_WALL * bay)
    return 0.0, float(max(1, round(length / bay)))


def _face(look: str, length: float) -> tuple[str, float]:
    """A wall's material and how many times its texture goes along it (`_bays`)."""
    if look in PLAIN and length < SHORT_WALL * BAY_M[look]:
        return _plain(look), length / BAY_M[look]
    return look, _bays(length, BAY_M[look])[1]


def _below(e0, n0, e1, n1, base, floor, bays: int, p: Plan, along, shown) -> list[tuple[float, float, int]]:
    """How many whole storeys fit under the floor along a wall on a slope, as (from, to, storeys) runs in shares of its
    length: bay by bay, each storey's own floor LOWER_CLEAR_M over the highest ground there."""
    if p.wall in SHED_WALLS + FACTORY_WALLS or floor - base < p.storey_m:
        return [(0.0, 1.0, 0)]
    at, high = _ground_along(e0, n0, e1, n1, along, shown)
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


def _ground_along(e0, n0, e1, n1, along, shown) -> tuple[np.ndarray, np.ndarray]:
    """The ground as shown at the points `along` a building's walls that are on one of them: how far along it (0 to 1), and
    how high."""
    d = np.array([e1 - e0, n1 - n0])
    t = (along - [e0, n0]) @ d / (d @ d)
    on = np.flatnonzero((np.hypot(*(along - [e0, n0] - np.outer(t, d)).T) < 0.05) & (t > -1e-6) & (t < 1 + 1e-6))
    on = on[np.argsort(t[on])]
    return t[on], shown[on]


def _walls(walls: list, base, floor, eave, p: Plan, group, ac, ac_dir, along, shown, doors: dict | None = None) -> int:
    """Outward-facing `walls` (`_edges`; the exterior ring is counter-clockwise): the part below the floor, the street storey, then
    the upper storeys one texture row each. Below the floor are as many storeys as the slope leaves room for (`_below`,
    from the ground as shown at the points `along` the walls), then the base: plain brick, or a shop's or an
    office's low one, and a shed's or a factory's, the texture's plinth band. `doors`: the garage doors, by the corner their
    wall starts at. Returns how many of them it drew."""
    street, drawn = floor + p.ground_m, 0
    for e0, n0, e1, n1, length in walls:
        out_n = ac_dir((n1 - n0) / length, -(e1 - e0) / length, 0.0)
        runs = [(e0, n0, e1, n1, length)]
        door = doors.get((float(e0), float(n0))) if doors and p.street_wall in HOUSE_LOOKS + SHED_WALLS else None
        if door is not None:
            top = min(street, eave)
            foot, head = _door_heights(door, length, *_ground_along(e0, n0, e1, n1, along, shown), top)
            if head - foot >= garage_doors.LOWEST_M:
                e, n = ((lambda m, a=a, b=b: a + (b - a) * m / length) for a, b in ((e0, e1), (n0, n1)))
                runs = [(e(a), n(a), e(b), n(b), b - a) for a, b in ((0.0, door.a), (door.b, length)) if b - a >= 0.05]
                _door(door, e, n, base, foot, head, floor, top, p, group, ac, out_n)
                drawn += 1
        for run in runs:
            _street_wall(*run, base, floor, min(street, eave), p, group, ac, out_n, along, shown)
        if eave > street + 0.01:
            rows = (eave - street) / p.storey_m
            upper, wide = _face(p.wall, length)
            group("wall", upper).quad(ac(e0, n0, street), ac(e1, n1, street), ac(e1, n1, eave), ac(e0, n0, eave), out_n,
                                      [(0.0, rows), (wide, rows), (wide, 0.0), (0.0, 0.0)])
    return drawn


def _underside(b: Building, heights) -> float:
    """How high the underside of a building over a street is: with room for a truck over the highest ground there, or as the map has it."""
    at = shapely.get_coordinates(shapely.segmentize(b.over, GROUND_STEP_M))
    ground = heights(at[:, 0], at[:, 1])[1]
    if b.over_m is not None:
        return float(np.nanmin(ground)) + b.over_m
    return float(np.nanmax(ground)) + b.room_m


def _over_street(b: Building, up: list, beside: list, base: float, under: float, eave: float, p: Plan, group, ac, ac_dir) -> None:
    """What of a building is over a street: its walls `up` from the `under`side, the walls `beside` the way through, and the ceiling."""
    look, bay, tall = _under(p.street_wall if p.street_wall in houses.WALLS else p.wall, p.base)
    for walls, low, high, kind in ((up, under, eave, "over"), (beside, base, under, "wall")):
        for e0, n0, e1, n1, length in walls:
            name, wide = _face(p.wall, length) if kind == "over" else (look, length / bay)
            rows = (high - low) / (p.storey_m if kind == "over" else tall)
            group(kind, name).quad(ac(e0, n0, low), ac(e1, n1, low), ac(e1, n1, high), ac(e0, n0, high),
                                     ac_dir((n1 - n0) / length, -(e1 - e0) / length, 0.0), [(0.0, rows), (wide, rows), (wide, 0.0), (0.0, 0.0)])
    for part in shapely.get_parts(b.over):
        if part.geom_type == "Polygon":
            ceiling = _corners(shapely.constrained_delaunay_triangles(part))
            _level(group("soffit", "soffit"), ceiling, under, -1.0, (ceiling - np.floor(b.poly.bounds[:2])) / 4, ac)


def _door_heights(door, length: float, at: np.ndarray, high: np.ndarray, top: float) -> tuple[float, float]:
    """The foot and head of a garage door: on the highest ground across it, and no nearer than 0.1 m to the wall's top."""
    ends = np.array([door.a, door.b]) / length
    ok = np.isfinite(high)
    if not ok.any():
        return 0.0, 0.0
    between = high[ok & (at > ends[0]) & (at < ends[1])]
    foot = float(max(np.interp(ends, at[ok], high[ok]).max(), between.max(initial=-np.inf)))
    return foot, min(foot + garage_doors.HEIGHT_M, top - 0.1)


def _door(door, e, n, base, foot, head, floor, top, p: Plan, group, ac, out_n) -> None:
    """A garage door, and the wall over and under it, with no window in it."""
    look, wide = p.street_wall, door.b - door.a

    def band(material: str, low: float, high: float, u1: float, v0: float, v1: float) -> None:
        if high - low > 0.01:
            group("wall", material).quad(ac(e(door.a), n(door.a), low), ac(e(door.b), n(door.b), low),
                                         ac(e(door.b), n(door.b), high), ac(e(door.a), n(door.a), high), out_n,
                                         [(0.0, v0), (u1, v0), (u1, v1), (0.0, v1)])

    for low, high in ((base, min(foot, floor)), (head, floor)):
        if look in HOUSE_LOOKS:
            under, bay, tall = _under(look, p.base)
            band(under, low, high, wide / bay, (high - low) / tall, 0.0)
        else:
            band(look, low, high, _bays(wide, BAY_M[look])[1], PLINTH_V[1], PLINTH_V[0])
    low = max(head, floor)
    band(_plain(look), low, top, wide / BAY_M[look], 1.0 - (low - floor) / p.ground_m, 1.0 - (top - floor) / p.ground_m)
    u0, u1 = ((door.colour + x) / len(garage_doors.COLOURS) for x in (0.02, 0.98))
    group("wall", GARAGE_DOOR).quad(
        ac(e(door.a), n(door.a), foot), ac(e(door.b), n(door.b), foot), ac(e(door.b), n(door.b), head),
        ac(e(door.a), n(door.a), head), out_n, [(u0, 1.0), (u1, 1.0), (u1, 0.0), (u0, 0.0)])


def _street_wall(e0, n0, e1, n1, length, base, floor, top, p: Plan, group, ac, out_n, along, shown) -> None:
    """A run of a wall, from its foot to the top of the street storey."""
    lower = p.street_wall if p.street_wall in houses.WALLS else p.wall  # what storeys under the street's have
    (look, u1), (upper, wide) = _face(p.street_wall, length), _face(lower, length)
    g = group("wall", look)
    if floor - base > 0.01:
        for a, b, storeys in _below(e0, n0, e1, n1, base, floor, max(int(wide), 1), p, along, shown):
            (ea, na), (eb, nb) = ((e0 + (e1 - e0) * f, n0 + (n1 - n0) * f) for f in (a, b))
            foot = floor - storeys * p.storey_m
            plain, uvs = g, [(0.0, PLINTH_V[1]), (u1, PLINTH_V[1]), (u1, PLINTH_V[0]), (0.0, PLINTH_V[0])]
            if p.wall in HOUSE_LOOKS or foot - base > BASE_FROM_M and p.wall not in OWN_FOOT:
                under, bay, tall = _under(lower, p.base)
                ua, ub, v = a * length / bay, b * length / bay, (foot - base) / tall
                plain, uvs = group("wall", under), [(ua, v), (ub, v), (ub, 0.0), (ua, 0.0)]
            plain.quad(ac(ea, na, base), ac(eb, nb, base), ac(eb, nb, foot), ac(ea, na, foot), out_n, uvs)
            if storeys:
                group("wall", upper).quad(
                    ac(ea, na, foot), ac(eb, nb, foot), ac(eb, nb, floor), ac(ea, na, floor), out_n,
                    [(a * wide, storeys), (b * wide, storeys), (b * wide, 0.0), (a * wide, 0.0)])
    g.quad(ac(e0, n0, floor), ac(e1, n1, floor), ac(e1, n1, top), ac(e0, n0, top), out_n,
           [(0.0, 1.0), (u1, 1.0), (u1, 1.0 - (top - floor) / p.ground_m), (0.0, 1.0 - (top - floor) / p.ground_m)])


def _under(look: str, base: str) -> tuple[str, float, float]:
    """What a house, a shop or an office on a slope stands on, by its walls and its `Plan.base`: the material, and how wide
    and high one repeat of its texture is."""
    if look == "half_timbered":
        look = "harling"  # its frame stands on a plastered foot
    return (_plain(look), houses.BAY_M, houses.STOREY_M) if look in houses.WALLS else (base, BAY_M[base], BASE_COURSES_M)


def _plain(look: str) -> str:
    """The material for the part of a wall no window belongs in."""
    return f"plain_{look}" if look in PLAIN else look


def _parapet(ring, eave, top, p: Plan, group, ac, ac_dir) -> None:
    """The parapet: the walls on past the roof, outside in the wall's texture, inside plain."""
    for e0, n0, e1, n1, length in _edges(ring):
        out_n = ac_dir((n1 - n0) / length, -(e1 - e0) / length, 0.0)
        u1 = _face(p.wall, length)[1]
        v = (top - eave) / p.storey_m if p.wall in PLAIN else GABLE_V[1]
        group("wall", _plain(p.wall)).quad(ac(e0, n0, eave), ac(e1, n1, eave), ac(e1, n1, top), ac(e0, n0, top), out_n,
                                           [(0.0, v), (u1, v), (u1, GABLE_V[0]), (0.0, GABLE_V[0])])
        group("soffit", "parapet").quad(ac(e1, n1, eave), ac(e0, n0, eave), ac(e0, n0, top), ac(e1, n1, top), -out_n,
                                        [(0, 0), (length / 4, 0), (length / 4, 0.25), (0, 0.25)])


def _collider(walls, base, top, b: _Builder, ac, ac_dir) -> None:
    for e0, n0, e1, n1, length in walls:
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
    c = _corners(tris if tris is not None else shapely.constrained_delaunay_triangles(poly))
    _level(roof, c, height, 1.0, (c - np.floor(poly.bounds[:2])) / ROOF_TILE_M, ac)


def _corners(tris: shapely.Geometry) -> np.ndarray:
    """A triangulation's triangles, (n, 3, 2)."""
    return shapely.get_coordinates(tris).reshape(-1, 4, 2)[:, :3]


def _level(b, corners: np.ndarray, height: float, up: float, uvs: np.ndarray, ac) -> None:
    """Level triangles at `height`, facing up (1) or down (-1)."""
    if len(corners):
        at = ac(corners[..., 0], corners[..., 1], np.full(corners.shape[:2], height))
        b.triangles(at if isinstance(at, np.ndarray) else np.stack(at, axis=-1),  # `LocalFrame.to_ac`, or its values
                    np.tile([0.0, up, 0.0], (len(corners), 1)), uvs)


def _soffits(outer: np.ndarray, inner: np.ndarray) -> list[np.ndarray]:
    """The undersides of many eaves, each as triangles (n, 3, 2)."""
    return _each_or_all(_soffit_corners, [outer, inner], np.zeros((0, 3, 2)))


def _soffit_corners(outer: np.ndarray, inner: np.ndarray) -> list[np.ndarray]:
    band = shapely.difference(outer, inner)
    out = [np.zeros((0, 3, 2))] * len(band)
    some = np.flatnonzero(~shapely.is_empty(band) & (shapely.area(band) >= 0.05))
    for k, c in zip(some.tolist(), _split_corners(shapely.constrained_delaunay_triangles(band[some]))):
        out[k] = c
    return out


def _split_corners(tris: np.ndarray) -> list[np.ndarray]:
    """Many triangulations' triangles, each (n, 3, 2)."""
    xy, of = shapely.get_coordinates(tris, return_index=True)
    return np.split(xy.reshape(-1, 4, 2)[:, :3], np.cumsum(np.bincount(of, minlength=len(tris)) // 4)[:-1])


def _each_or_all(work, args: list[np.ndarray], failed) -> list:
    """`work` over many buildings at once, which returns a list of one result each. Where GEOS fails on one of them,
    each is done alone and the failing ones get `failed`."""
    if not len(args[0]):
        return []
    try:
        return work(*args)
    except GEOSException:
        if len(args[0]) == 1:
            return [failed]
        return [r for k in range(len(args[0])) for r in _each_or_all(work, [a[k:k + 1] for a in args], failed)]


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


def _gable(roof, walls, soffit, poly: shapely.Polygon, eave: float, p: Plan, ac, ac_dir) -> np.ndarray:
    """A ridge along the minimum rectangle's long axis, two slopes down to eaves `p.overhang` past the long walls, and
    every wall carried up to the slopes over it: a triangle at each end of a rectangle, and on a footprint with a
    notch, the wall set back in it too (a triangle on the rectangle's end hung clear of that one, in game, Dec 2026).
    Gives its slopes' triangles, (n, 3, 3) easting, northing, height."""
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
        """The roof over points (..., 2)."""
        return eave + slope * (span / 2 - np.abs((np.asarray(pts) - middle) @ across))

    # The slopes cover the footprint and `p.overhang` past its long walls, never past its ends.
    over = across * p.overhang
    ring = np.asarray(poly.exterior.coords)
    edges = np.stack([ring[:-1], ring[1:]], axis=1)
    strips = shapely.convex_hull(shapely.multipoints(np.concatenate([edges + over, edges - over], axis=1)))
    cover = shapely.union_all([*strips, poly])
    origin = np.floor(np.asarray(poly.bounds[:2]))
    far = 2.0 * float(np.hypot(*sides[:2]))
    past = cover.difference(poly) if p.overhang > 0 else None
    parts = []
    for sign in (1.0, -1.0):
        half = shapely.Polygon(np.vstack([ridge[0] - long * far, ridge[1] + long * far,
                                          ridge[1] + long * far + across * sign * far,
                                          ridge[0] - long * far + across * sign * far]))
        parts.append((sign, _corners(shapely.constrained_delaunay_triangles(_clean(cover.intersection(half)))),
                      _corners(shapely.constrained_delaunay_triangles(_clean(past.intersection(half))))
                      if p.overhang > 0 else np.zeros((0, 3, 2))))
    slopes = [np.concatenate([tops, height(tops)[..., None]], axis=2) for _, tops, _ in parts]
    for (sign, _, unders), faces in zip(parts, slopes):
        _roof_faces(roof, faces, origin, ac)
        down = across * -sign * slope  # the slope's underside: it falls away from the ridge
        under = np.array([*down, -1.0]) / np.hypot(slope, 1.0)
        if len(unders):
            soffit.triangles(np.stack(ac(unders[..., 0], unders[..., 1], height(unders)), axis=-1),
                             np.tile(ac_dir(*under), (len(unders), 1)), (unders - origin) / 4)
    for e0, n0, e1, n1, length in _edges(np.asarray(poly.exterior.coords)[:-1]):
        p0, p1 = np.array([e0, n0]), np.array([e1, n1])
        o0, o1 = (p0 - middle) @ across, (p1 - middle) @ across
        line = [p0, p0 + (p1 - p0) * o0 / (o0 - o1), p1] if o0 * o1 < -1e-9 else [p0, p1]
        out_n = ac_dir((n1 - n0) / length, -(e1 - e0) / length, 0.0)
        wide = _face(p.wall, length)[1]
        for q0, q1 in zip(line, line[1:]):
            h0, h1 = height([q0, q1])
            if max(h0, h1) - eave < 0.01:
                continue
            u0, u1 = (wide * np.linalg.norm(q - p0) / length for q in (q0, q1))
            rise = max(slope * span / 2, 1e-6)
            foot, a_metre = (rise / p.storey_m, 1 / p.storey_m) if p.wall in PLAIN else (GABLE_V[1], GABLE_V[1] / rise)
            v0, v1 = (foot - a_metre * (h - eave) for h in (h0, h1))
            low = [(ac(*q0, eave), (u0, foot)), (ac(*q1, eave), (u1, foot))]
            high = [(ac(*q, h), (u, v)) for q, h, u, v in ((q1, h1, u1, v1), (q0, h0, u0, v0)) if h - eave >= 0.01]
            corners = low + high
            (walls.triangle if len(corners) == 3 else walls.quad)(*(q for q, _ in corners), out_n,
                                                                  [uv for _, uv in corners])
    return np.concatenate(slopes)


RING_STEP_M = 0.3


def hipped_faces(poly: shapely.Polygon, pitch: float, max_rise: float = MAX_RISE_M) -> np.ndarray:
    """A hipped roof over any footprint, as triangles (k, 3, 3) of (along, across, rise above the eaves) in the
    footprint's own coordinates: the straight skeleton's roof, traced as mitred inward offsets of the outline. Between
    two offsets with the same vertices each face is the quad joining them, exactly planar; where the outline's shape
    changes (a hip meets the ridge, a wing splits off) the RING_STEP_M band between is triangulated as it stands.
    Capped flat at `max_rise`."""
    return _hips(np.array([poly], dtype=object), np.array([pitch]), np.array([max_rise]))[0]


def _hips(polys: np.ndarray, pitch: np.ndarray, max_rise: np.ndarray) -> list[np.ndarray]:
    """`hipped_faces` for many footprints: GEOS and numpy take them all in one call each, which costs a third of a call
    per footprint."""
    slope = np.tan(pitch)
    d_cap = max_rise / slope
    inradius = _widths(polys) / 2 + RING_STEP_M
    steps = []
    for cap, r in zip(d_cap.tolist(), inradius.tolist()):
        ds = np.arange(RING_STEP_M, min(cap, r) + 1e-9, RING_STEP_M)
        steps.append(np.append(ds[ds < cap - 1e-6], cap) if cap <= r else ds)
    of = np.repeat(np.arange(len(polys)), [len(ds) for ds in steps])
    offsets = in_parts(partial(shapely.buffer, join_style="mitre", mitre_limit=50.0), polys[of], -np.concatenate(steps))
    offsets, offset_rings = _clean_rings(offsets)
    traced = []
    start = 0
    for poly, ds, m in zip(polys, steps, slope.tolist()):
        traced.append(_trace(_rings(poly), ds.tolist(), offsets[start:start + len(ds)],
                             offset_rings[start:start + len(ds)], m))
        start += len(ds)
    # What's left for GEOS: the bands between two outlines whose shapes differ, and each roof's top.
    bands = [(k, i, piece) for k, pieces in enumerate(traced) for i, piece in enumerate(pieces) if type(piece) is tuple]
    for (k, i, _), faces in zip(bands, _bands([piece for *_, piece in bands])):
        traced[k][i] = faces
    return _merge_planes([np.concatenate(pieces) if pieces else np.zeros((0, 3, 3)) for pieces in traced])


def _trace(last: list[np.ndarray], ds: list[float], offsets, offset_rings, slope: float) -> list:
    """One roof's pieces from the eaves up: arrays of triangles, and where the outline's shape changes, the band
    between as (rings, their distance in, the outline inside, its distance in, the slope) for `_bands`."""
    pieces: list = []
    last_d = 0.0
    prev, prev_d = last, 0.0
    for d, cur, rings in zip(ds, offsets, offset_rings):
        if not rings:  # nothing left, or a sliver too thin to have an outline
            break
        if _matches(last, last_d, rings, d):
            prev, prev_d = rings, d
        else:
            pieces += _band_quads(last, last_d, prev, prev_d, slope)
            if prev:
                pieces.append((prev, prev_d, cur, d, slope))
            last, last_d = rings, d
            prev, prev_d = rings, d
    # The top: what's left of the last offset, flat at its own height (a ridge's sliver, or a wide roof's cap).
    pieces += _band_quads(last, last_d, prev, prev_d, slope)
    pieces.append((prev, prev_d, None, prev_d, slope))
    return pieces


def _merge_planes(roofs: list[np.ndarray]) -> list[np.ndarray]:
    """Each roof's triangles joined face by face and triangulated again: the offsets leave each face in a strip of
    bands, four to ten times the triangles it needs. Triangles in one plane (to a centimetre) are unioned in plan and
    the outline triangulated; each corner keeps the height it had, so neighbouring faces still meet exactly."""
    roof = np.repeat(np.arange(len(roofs)), [len(f) if len(f) >= 3 else 0 for f in roofs])
    if not len(roof):
        return roofs
    tri = np.concatenate([f for f in roofs if len(f) >= 3])
    u, v = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    n = np.cross(u, v)
    area2 = np.linalg.norm(n, axis=1)
    keep = area2 > 1e-9
    roof, tri, n, area2 = roof[keep], tri[keep], n[keep], area2[keep]
    n = n / area2[:, None] * np.sign(n[:, 2:3] + 1e-12)
    off = (n * tri[:, 0]).sum(axis=1)
    key = np.column_stack([roof, np.round(n * 200), np.round(off * 50)]).astype(np.int64)
    plane, count = _groups(key)
    order = np.argsort(plane, kind="stable")
    planes = np.split(order, np.cumsum(count)[:-1])
    polys = shapely.polygons(np.concatenate([tri[:, :, :2], tri[:, :1, :2]], axis=1))
    several = np.flatnonzero(count > 2)
    merged = np.empty(len(several), dtype=object)
    for n in np.unique(count[several]).tolist():  # those of as many triangles together: a call for each took a second
        same = np.flatnonzero(count[several] == n)
        merged[same] = shapely.union_all(polys[np.stack([planes[g] for g in several[same].tolist()])], axis=1)
    parts, owner = shapely.get_parts(merged, return_index=True)
    big = shapely.area(parts) > 1e-6
    owner = several[owner[big]]
    # The bands' corners along a hip or ridge go: the line runs straight on. Then every face's triangles at once.
    cut = shapely.constrained_delaunay_triangles(shapely.simplify(parts[big], 0.002))
    cut, at = shapely.get_parts(cut, return_index=True)
    of = owner[at]
    # Each new corner takes the nearest old one of its own roof: the roofs are set apart in a third direction.
    corners = tri.reshape(-1, 3)
    lookup = cKDTree(np.column_stack([corners[:, :2], np.repeat(roof, 3) * APART_M]))
    first = order[np.cumsum(count) - count]  # a triangle of each plane
    ask = np.column_stack([shapely.get_coordinates(cut).reshape(-1, 4, 2)[:, :3].reshape(-1, 2),
                           np.repeat(roof[first[of]], 3) * APART_M])
    dist, idx = lookup.query(ask)
    new = corners[idx].reshape(-1, 3, 3)
    missed = np.bincount(of, weights=dist.reshape(-1, 3).max(axis=1) > 1e-3, minlength=len(count)) > 0
    fewer = np.bincount(of, minlength=len(count)) < count
    better = np.zeros(len(count), bool)
    better[several] = True
    better &= fewer & ~missed
    old_rows, new_rows = order[~better[plane[order]]], np.flatnonzero(better[of])
    g = np.concatenate([plane[old_rows], of[new_rows]])
    by_plane = np.argsort(g, kind="stable")
    out = np.concatenate([tri[old_rows], new[new_rows]])[by_plane]
    ends = np.cumsum(np.bincount(roof[first[g]], minlength=len(roofs)))[:-1]
    return [f if len(f) < 3 else joined for f, joined in zip(roofs, np.split(out, ends))]


APART_M = 1e5


def _groups(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Which distinct row each row of an integer array is, in the rows' own order, and how many are each."""
    order = np.lexsort(rows.T[::-1])
    new = np.ones(len(rows), bool)
    new[1:] = (rows[order[1:]] != rows[order[:-1]]).any(axis=1)
    group = np.empty(len(rows), np.int64)
    group[order] = np.cumsum(new) - 1
    return group, np.bincount(group)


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
            xy = np.asarray(r.coords)[:-1]
            xy = _straightened(xy, np.array([len(xy)]))[0]
            if len(xy) >= 3:
                out.append(xy)
    return out


def _clean_rings(offsets: np.ndarray) -> tuple[list, list]:
    """Each offset cleaned (`_clean`), and its rings (`_rings`)."""
    geoms: list = [None] * len(offsets)
    rings: list = [None] * len(offsets)
    whole = ((shapely.get_type_id(offsets) == shapely.GeometryType.POLYGON) & (shapely.area(offsets) > 1e-4)
             & (shapely.get_num_interior_rings(offsets) == 0))
    plain = np.flatnonzero(whole)
    good = shapely.orient_polygons(offsets[plain], exterior_cw=False)
    xy, of = shapely.get_coordinates(good, return_index=True)
    size = np.bincount(of, minlength=len(good))
    closing = np.cumsum(size) - 1
    for k, g, ring in zip(plain.tolist(), good, _straightened(np.delete(xy, closing, axis=0), size - 1)):
        geoms[k], rings[k] = g, [ring] if len(ring) >= 3 else []
    for k in np.flatnonzero(~whole).tolist():
        geoms[k] = _clean(offsets[k])
        rings[k] = _rings(geoms[k]) if geoms[k] is not None else None
    return geoms, rings


def _straightened(xy: np.ndarray, size: np.ndarray, min_edge: float = 0.01, min_turn: float = 1e-3) -> list[np.ndarray]:
    """Rings (`size` points each, one after another in `xy`) without repeated points and points where they run straight
    on, which an offset adds and drops at will: they'd read as the outline changing shape."""
    for _ in range(3):
        if not len(xy):
            break
        some = size[size > 0]
        end = np.cumsum(some)
        before, after = np.arange(len(xy)) - 1, np.arange(len(xy)) + 1
        before[end - some], after[end - 1] = end - 1, end - some
        prev, nxt = xy - xy[before], xy[after] - xy
        lp, ln = np.linalg.norm(prev, axis=1), np.linalg.norm(nxt, axis=1)
        cross = np.abs(prev[:, 0] * nxt[:, 1] - prev[:, 1] * nxt[:, 0]) / np.maximum(lp * ln, 1e-12)
        ring = np.repeat(np.arange(len(size)), size)
        keep = ((lp > min_edge) & (cross > min_turn)) | (size[ring] < 4)
        if keep.all():
            break
        xy, size = xy[keep], np.bincount(ring[keep], minlength=len(size))
    return np.split(xy, np.cumsum(size)[:-1])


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
    if len(a) != len(b) or sorted(map(len, a)) != sorted(map(len, b)):
        return None
    flat_b = np.concatenate(b)
    owner = np.repeat(np.arange(len(b)), [len(r) for r in b]) if len(b) > 1 else None
    out = []
    used = set()
    for ring in a:
        target = ring + _mitres_cached(ring) * (b_d - a_d)
        dist = np.hypot(flat_b[:, 0] - target[:, :1], flat_b[:, 1] - target[:, 1:])
        j = dist.argmin(axis=1)
        if dist.min(axis=1).max() > 0.02 + 0.02 * (b_d - a_d):
            return None
        mine = set(j.tolist())
        if (len(a) > 1 and len(set(owner[j].tolist())) != 1) or not used.isdisjoint(mine):
            return None
        used |= mine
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
    out = []
    for ring, idx in zip(a, corr):
        p = np.column_stack([ring, np.full(len(ring), a_d * slope)])
        q = np.column_stack([flat_b[idx], np.full(len(ring), b_d * slope)])
        on = np.r_[1:len(ring), 0]
        out.append(np.stack([np.stack([p, p[on], q[on]], axis=1), np.stack([p, q[on], q], axis=1)],
                            axis=1).reshape(-1, 3, 3))
    return out


def _bands(pieces: list[tuple]) -> list[np.ndarray]:
    """The bands between two offsets whose shapes differ, triangulated as they stand, each vertex at its own offset's
    height; with no offset inside, the area the rings bound, flat."""
    out = [np.zeros((0, 3, 3))] * len(pieces)
    area = _areas([rings for rings, *_ in pieces])
    inner = np.array([b for _, _, b, *_ in pieces], dtype=object)
    band = np.flatnonzero(~shapely.is_missing(inner))
    area[band] = shapely.difference(area[band], inner[band])
    some = ~shapely.is_empty(area)
    some[shapely.is_missing(inner)] &= shapely.area(area[shapely.is_missing(inner)]) >= 1e-4
    some = np.flatnonzero(some)
    if not len(some):
        return out
    tris, of = shapely.get_coordinates(shapely.constrained_delaunay_triangles(area[some]), return_index=True)
    tris, of = tris.reshape(-1, 4, 2)[:, :3], of[::4]
    a_h, b_h = (np.array([pieces[k][i] * pieces[k][4] for k in some.tolist()]) for i in (1, 3))
    # A piece with nothing inside has no inner outline: every distance to it is NaN, so all its corners are level.
    edge = shapely.boundary(inner[some])
    on_b = shapely.distance(np.repeat(edge[of], 3), shapely.points(tris.reshape(-1, 2))).reshape(-1, 3) < 1e-6
    faces = np.concatenate([tris, np.where(on_b, b_h[of, None], a_h[of, None])[..., None]], axis=2)
    for k, f in zip(some.tolist(), np.split(faces, np.cumsum(np.bincount(of, minlength=len(some)))[:-1])):
        out[k] = f
    return out


def _areas(rings: list[list[np.ndarray]]) -> np.ndarray:
    """The area each set of rings bounds (counter-clockwise exteriors, clockwise holes)."""
    out = np.empty(len(rings), dtype=object)
    lone = [k for k, r in enumerate(rings) if len(r) == 1]
    if lone:
        rs = [rings[k][0] for k in lone]
        loops = shapely.linearrings(np.concatenate(rs), indices=np.repeat(np.arange(len(rs)), [len(r) for r in rs]))
        ccw = shapely.is_ccw(loops)
        polys = shapely.polygons(loops)
        polys[~ccw] = None  # a hole in nothing
        out[lone] = shapely.union_all(polys[:, None], axis=1)
    for k, r in enumerate(rings):
        if len(r) != 1:
            out[k] = _polygon_from_rings(r)
    return out


def _polygon_from_rings(rings: list[np.ndarray]) -> shapely.Geometry:
    shells, holes = [], []
    for r in rings:
        (shells if shapely.LinearRing(r).is_ccw else holes).append(shapely.Polygon(r))
    g = shapely.unary_union(shells)
    if holes:
        g = g.difference(shapely.unary_union(holes))
    return g


@dataclass
class Hip:
    """A hipped roof ready to draw: its faces (rises above its eaves) and its eaves' underside (`_soffits`)."""

    faces: np.ndarray
    soffit: np.ndarray


HIPS_AT_ONCE = 200


def hips(polys: list[shapely.Polygon], pitch: list[float], overhang: list[float]) -> list[Hip | None]:
    """Hipped roofs over many footprints; None where GEOS can't build one (a degenerate or self-touching footprint:
    "Unable to find a convex corner", 21 Dec 2026), for the caller to draw flat."""
    out: list[Hip | None] = []
    for i in range(0, len(polys), HIPS_AT_ONCE):
        part = slice(i, i + HIPS_AT_ONCE)
        inner = np.array(polys[part], dtype=object)
        out += _each_or_all(_hips_over, [inner, np.array(pitch[part], float), np.array(overhang[part], float)], None)
    return out


def _hips_over(inner: np.ndarray, pitch: np.ndarray, overhang: np.ndarray) -> list[Hip]:
    outer, wide = inner.copy(), overhang > 0
    outer[wide] = shapely.buffer(inner[wide], overhang[wide], join_style="mitre", mitre_limit=3.0)
    outer = shapely.orient_polygons(outer, exterior_cw=False)
    faces = _hips(outer, pitch, MAX_RISE_M + overhang * np.tan(pitch))
    under = [np.zeros((0, 3, 2))] * len(inner)
    for k, c in zip(np.flatnonzero(wide).tolist(), _soffits(outer[wide], inner[wide])):
        under[k] = c
    return [Hip(f, c) for f, c in zip(faces, under)]


def _may_have_solar(b: Building, p: Plan) -> bool:
    """A house, not a shed, a block of flats or a row of shops."""
    return p.wall in HOUSE_LOOKS and p.storeys <= 2 and b.poly.area < SOLAR_MOST_M2 and b.coverage < CBD_COVERAGE


def _hipped(roof, soffit, poly: shapely.Polygon, hip: Hip, eave: float, p: Plan, ac) -> np.ndarray:
    """Draw it; its slopes' triangles, (n, 3, 3) easting, northing, height."""
    lo = eave - p.overhang * np.tan(p.pitch)
    faces = np.asarray(hip.faces, float).reshape(-1, 3, 3) + [0.0, 0.0, lo]
    if len(faces):
        _roof_faces(roof, faces, np.floor(np.asarray(poly.bounds[:2])), ac)
    _level(soffit, hip.soffit, lo, -1.0, (hip.soffit - np.floor(poly.bounds[:2])) / 4, ac)
    return faces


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
