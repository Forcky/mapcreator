"""Open roofs: petrol stations' canopies, and the awnings, shelters, shade roofs and carports beside the road.

OpenStreetMap maps some 58,000 roofs without walls in Australia (`building=roof`, and 16,000 carports, Dec 2026). They were
drawn as closed sheds. An open roof (`buildings.CANOPY`) now stands on posts, with nothing between them:

- **A petrol station's canopy** is one on or beside a mapped station (`amenity=fuel`, `mark_fuel`; 7,700 in Australia, about
  4,000 with a canopy mapped). It's a flat deck with its underside 5.05 m up and its top 0.9 m higher, as in the plans of a
  service station at Windang, NSW (Wollongong City Council's DA-2020/291). Rows of pumps stand under it on raised
  islands, a column by every other one. Where OSM maps the station's ground too, a price board stands on it beside the
  road (`price_boards`). The ground is paved: the station's as mapped, or a car's width round the canopy (`forecourts`).
- **An awning**, a roof against a building, is a thin flat deck with posts along its outer edge. A narrow one on a shop
  hangs from the wall.
- **Any other** keeps the pitched roof a shed of its shape would have, on posts round its edge, with a ceiling.

**What's estimated:** the heights, where the source has none, the posts, the pumps (their number and places) and the price
board, whose prices are made up. The colours are plain stripes, chosen by the place, and no brand's: no name or logo is drawn.

A post, a pump and the board's legs are solid within reach of the road; a car can drive between them.
"""

from __future__ import annotations

import zlib
from dataclasses import replace

import numpy as np
import shapely
from PIL import Image, ImageDraw

from mapcreator.core.lettering import font

MATERIAL = "canopy"  # everything of a canopy's own: its edge, posts, pumps, islands and board, in one texture
LIGHT = "canopy_light"  # the light panels under a petrol station's
LIGHT_EMISSIVE = "244, 248, 255, 0.04"  # their glow at night, as strong as a street light's lens

FUEL_NEAR_M = 15.0  # a roof this near a station mapped as a point (or on or touching its mapped ground) is its canopy
FUEL_MIN_M2 = 40.0  # smaller, and it's the station's gas bottle cage or its car wash's awning
FORECOURT_M = 7.0  # what's paved round a canopy whose station's ground isn't mapped: a lane for cars
FUEL_CLEAR_M, FUEL_DECK_M = 5.05, 0.9
FUEL_COLUMN_M = 0.45
ROW_M, ISLAND_M = 8.5, 9.0  # between the rows of pumps, and between the islands along one
ISLAND = (4.6, 1.1, 0.15)  # an island's length, width and height
PUMP = (0.95, 0.55, 1.85)
LIGHT_PANEL = (1.2, 0.6)

CLEAR_M = (2.4, 5.0)  # the least and most under any other open roof whose height isn't known
AWNING_CLEAR_M = 3.0
DECK_M = 0.2
TOUCHING_M = 0.6  # an awning is this near a building
HANGING_M = 4.0  # and one on a shop, no deeper than this, has no posts
POST_M, BIG_POST_M, BIG_M2 = 0.12, 0.2, 100.0
POST_INSET_M = 0.25
POST_EVERY_M = 6.0
POST_CLEAR_M = 0.3  # from the edge of a road
MAX_POSTS = 40
SINK_M = 0.4

BOARD = (2.2, 6.0, 0.35)  # the price board's width, height and thickness
BOARD_FACE_M = 5.0  # from its top down: the rest is its legs
BOARD_INSET_M = 1.8  # inside the station's ground
BOARD_REACH_M = 30.0  # none stands further from the road's edge than this


# =====================================================================================================================
# WHICH ARE PETROL STATIONS
# =====================================================================================================================

def mark_fuel(buildings: list, stations: list) -> int:
    """Mark the open roofs that are petrol stations' (`Building.fuel`), given the `stations` as mapped: a point, or the
    station's ground or building. How many there are."""
    roofs = [b for b in buildings if b.kind == "canopy" and b.poly.area >= FUEL_MIN_M2]
    if not roofs or not stations:
        return 0
    points = shapely.get_type_id(stations) == shapely.GeometryType.POINT
    near = shapely.STRtree([b.poly for b in roofs])
    reach = np.where(points, FUEL_NEAR_M, 0.5)
    for k in np.unique(near.query(np.array(stations, dtype=object), "dwithin", reach)[1]).tolist():
        roofs[k].fuel = True
    return sum(b.fuel for b in roofs)


def grounds(stations: list) -> list:
    """The stations' ground, where it's mapped as an area."""
    return [g for g in stations if shapely.get_dimensions(g) == 2]


def forecourts(stations: list, buildings: list) -> list:
    """The ground to pave: each station's as mapped, and FORECOURT_M round a canopy whose station is only a point."""
    mapped = grounds(stations)
    roofs = [b.poly for b in buildings if b.fuel]
    if roofs and mapped:
        on = shapely.STRtree(roofs).query(np.array(mapped, dtype=object), "dwithin", 0.5)[1]
        roofs = [p for k, p in enumerate(roofs) if k not in set(on.tolist())]
    return mapped + [p.buffer(FORECOURT_M, join_style="mitre") for p in roofs]


# =====================================================================================================================
# THE ROOFS
# =====================================================================================================================

def clear_height(b, attached: bool) -> float:
    """How high an open roof's underside is above the ground under it."""
    if b.fuel:
        clear = FUEL_CLEAR_M if b.height is None else b.height - FUEL_DECK_M
        return float(np.clip(clear, 3.8, 7.5))
    if b.eave is not None or b.height is not None:
        return float(np.clip(b.eave if b.eave is not None else b.height - DECK_M, 2.2, 12.0))
    return AWNING_CLEAR_M if attached else float(np.clip(2.3 + b.poly.area / 90.0, *CLEAR_M))


def posts(b, others: shapely.Geometry | None, shop: bool = False) -> np.ndarray:
    """Where an open roof's posts stand: at its corners and every POST_EVERY_M between them, just inside its edge, but none
    against another building (`others`, those that touch it), which holds that side up. A narrow one on a `shop` hangs from
    its wall over the footpath; a carport or a verandah on a house doesn't."""
    inner = shapely.simplify(b.poly, 0.5).buffer(-POST_INSET_M, join_style="mitre")
    if inner.is_empty:
        return shapely.get_coordinates(b.poly.representative_point())
    if inner.geom_type != "Polygon":
        inner = max(inner.geoms, key=lambda g: g.area)
    ring = shapely.segmentize(inner.exterior, POST_EVERY_M)
    at = np.array(ring.coords)[:-1]
    if len(at) > MAX_POSTS:
        at = at[np.linspace(0, len(at), MAX_POSTS, endpoint=False).astype(int)]
    if others is not None:
        if shop and min(rect_sides(b.poly)) <= HANGING_M:
            return np.zeros((0, 2))
        at = at[shapely.distance(shapely.points(at), others) > TOUCHING_M + POST_INSET_M]
    return at


def off_the_road(at: np.ndarray, road: shapely.Geometry | None, held: bool) -> np.ndarray:
    """Those of an open roof's posts that don't stand on a `road`: a shop's awning over a wide street's footpath had its posts in the
    lane (Karangahape Road, Auckland). One that's `held` by a building needs none; another keeps its posts if there'd be none left."""
    if road is None or not len(at):
        return at
    off = shapely.distance(shapely.points(at), road) > POST_CLEAR_M
    return at[off] if held or off.any() else at


def rect_sides(poly) -> tuple[float, float]:
    c = np.array(shapely.minimum_rotated_rectangle(poly).exterior.coords)
    return float(np.hypot(*(c[1] - c[0]))), float(np.hypot(*(c[2] - c[1])))


def islands(poly) -> list[tuple[np.ndarray, np.ndarray, bool]]:
    """A petrol station's pump islands: each one's middle, the way it runs, and whether a column stands on it. In rows along
    the canopy, ROW_M or so apart."""
    c = np.array(shapely.minimum_rotated_rectangle(poly).exterior.coords)[:-1]
    if np.hypot(*(c[1] - c[0])) < np.hypot(*(c[2] - c[1])):
        c = np.roll(c, -1, axis=0)
    length, width = np.hypot(*(c[1] - c[0])), np.hypot(*(c[3] - c[0]))
    along, across = (c[1] - c[0]) / max(length, 1e-9), (c[3] - c[0]) / max(width, 1e-9)
    rows, each = (int(np.clip(round(d / every), 1, most)) for d, every, most in ((width, ROW_M, 5), (length, ISLAND_M, 8)))
    inside = poly.buffer(-0.8)
    out = []
    for r in range(rows):
        row = [c[0] + along * length * (k + 0.5) / each + across * width * (r + 0.5) / rows for k in range(each)]
        row = [m for m in row if shapely.intersects_xy(inside, *m)]
        out += [(m, along, k % 2 == 0 or k == len(row) - 1) for k, m in enumerate(row)]
    return out


def scheme(poly) -> int:
    """Which of the plain colour schemes a station has: by its place, so it's the same in every build."""
    x, y = poly.centroid.coords[0]
    return zlib.crc32(f"{x:.0f},{y:.0f}".encode()) % len(SCHEMES)


class Drawer:
    """Puts open roofs into `buildings.building_meshes`' groups. `ground(e, n)` gives the elevation model's and the drawn
    ground's height at some points."""

    def __init__(self, group, collider, ground, ac, ac_dir) -> None:
        self.group, self.collider, self.ground, self.ac, self.ac_dir = group, collider, ground, ac, ac_dir

    def box(self, b, centre, along, size, base: float, top: float, patch, lid: str | None = None, ends=None) -> None:
        """An upright box: its middle, the way its length runs, (length, width), and a patch of the texture for its long
        sides (and one for its `ends`). `lid`: the patch on top; none where it isn't seen."""
        across = np.array([-along[1], along[0]])
        a, w = along * size[0] / 2, across * size[1] / 2
        c = [centre - a - w, centre + a - w, centre + a + w, centre - a + w]
        for k, n in enumerate((-across, along, across, -along)):
            self.wall(b, c[k], c[(k + 1) % 4], base, top, n, patch if k % 2 == 0 or ends is None else ends)
        if lid is not None:
            u0, v0, u1, v1 = PATCHES[lid]
            b.quad(*(self.ac(*p, top) for p in c), np.array([0.0, 1.0, 0.0]), [(u0, v1), (u1, v1), (u1, v0), (u0, v0)])

    def wall(self, b, p, q, base, top, normal, patch) -> None:
        u0, v0, u1, v1 = PATCHES[patch] if patch is not None else (0, 0, 1, 1)
        b.quad(self.ac(*p, base), self.ac(*q, base), self.ac(*q, top), self.ac(*p, top), self.ac_dir(*normal, 0.0),
               [(u0, v1), (u1, v1), (u1, v0), (u0, v0)])

    def solid(self, centre, along, size, base, top) -> None:
        if self.collider is not None:
            self.box(self.collider, centre, along, size, base, top, None)

    def edge(self, poly, base: float, top: float, patch: str) -> None:
        """A deck's edge, all round."""
        b = self.group("canopy", MATERIAL)
        ring = np.asarray(poly.exterior.coords)
        for p, q in zip(ring[:-1], ring[1:]):
            d = q - p
            if (length := float(np.hypot(*d))) >= 0.05:
                self.wall(b, p, q, base, top, (d[1] / length, -d[0] / length), patch)

    def post(self, at, size: float, top: float) -> None:
        low, _ = self.ground(np.array([at[0]]), np.array([at[1]]))
        if np.isfinite(low[0]):
            along = np.array([1.0, 0.0])
            self.box(self.group("canopy", MATERIAL), at, along, (size, size), low[0] - SINK_M, top, "post")
            self.solid(at, along, (max(size, 0.2),) * 2, low[0] - SINK_M, top)

    def pumps(self, poly, soffit: float, colour: int) -> int:
        """The islands under a petrol station's canopy, with a pump on each, their columns and the lights over them."""
        b, lights = self.group("canopy", MATERIAL), self.group("light", LIGHT)
        found = islands(poly)
        for m, along, column in found:
            low, high = (float(h[0]) for h in self.ground(np.array([m[0]]), np.array([m[1]])))
            if not np.isfinite(low):
                continue
            top = high + ISLAND[2]
            self.box(b, m, along, ISLAND[:2], low - SINK_M, top, "concrete", lid="concrete")
            self.box(b, m, along, PUMP[:2], top, top + PUMP[2], f"pump_{colour}", lid="post", ends="post")
            self.solid(m, along, PUMP[:2], low - SINK_M, top + PUMP[2])
            if column:
                self.post(m + along * (ISLAND[0] / 2 - 0.6), FUEL_COLUMN_M, soffit)
            for side in (-1.8, 1.8):
                c = m + np.array([-along[1], along[0]]) * side
                if not poly.buffer(-0.8).intersects(shapely.Point(c)):
                    continue
                a, w = along * LIGHT_PANEL[0] / 2, np.array([-along[1], along[0]]) * LIGHT_PANEL[1] / 2
                lights.quad(*(self.ac(*p, soffit - 0.02) for p in (c - a - w, c + a - w, c + a + w, c - a + w)),
                            np.array([0.0, -1.0, 0.0]), [(0, 1), (1, 1), (1, 0), (0, 0)])
        return len(found)


# =====================================================================================================================
# THE PRICE BOARD
# =====================================================================================================================

def price_boards(stations: list, canopies: list, centre_xy: np.ndarray, clear: shapely.Geometry,
                 standing: list = ()) -> list[tuple]:
    """Where the stations' price boards stand: (middle, the way the board's width runs, colour scheme) each. On the
    station's own mapped ground, at the place nearest the road, square to it, and clear of the road and all that's kept
    clear beside it (`clear`) and of every building (`standing`). None for a station with no canopy marked, or no ground
    mapped."""
    line = shapely.LineString(np.asarray(centre_xy)[:, :2])
    roofs = shapely.union_all([b.poly for b in canopies if b.fuel])
    walls = shapely.STRtree(list(standing))
    out = []
    for ground in grounds(stations):
        if roofs.is_empty or not ground.dwithin(roofs, 0.5):
            continue
        near = [walls.geometries[k] for k in walls.query(ground)]
        # Only what's round the station: all of a city's streets widened anew for each one took minutes (Dec 2026).
        beside = clear.intersection(shapely.box(*shapely.bounds(ground)).buffer(BOARD_REACH_M + BOARD[0], join_style="mitre"))
        free = ground.buffer(-BOARD_INSET_M).difference(beside.buffer(BOARD[0] / 2))
        free = free.difference(shapely.union_all([*near, roofs]).buffer(2.0))
        if free.is_empty or not free.dwithin(beside, BOARD_REACH_M):
            continue
        at, on = (shapely.get_coordinates(shapely.shortest_line(free, line)))
        away = at - on
        if (d := float(np.hypot(*away))) < 1.0:
            continue
        mine = [b.poly for b in canopies if b.fuel and ground.dwithin(b.poly, 0.5)]
        out.append((at, away / d, scheme(max(mine, key=lambda p: p.area))))
    return out


def draw_board(d: Drawer, board: tuple) -> bool:
    at, along, colour = board
    low, high = (float(h[0]) for h in d.ground(np.array([at[0]]), np.array([at[1]])))
    if not np.isfinite(low):
        return False
    b, top = d.group("canopy", MATERIAL), high + BOARD[1]
    d.box(b, at, along, (BOARD[0], BOARD[2]), top - BOARD_FACE_M, top, f"board_{colour}", lid="post", ends="post")
    for side in (-1, 1):
        d.box(b, at + along * side * (BOARD[0] / 2 - 0.25), along, (0.2, 0.2), low - SINK_M, top - BOARD_FACE_M, "post")
    d.solid(at, along, (BOARD[0], BOARD[2]), low - SINK_M, top)
    return True


# =====================================================================================================================
# THE TEXTURES
# =====================================================================================================================

WHITE, GREY, DARK = (232, 232, 228), (150, 152, 152), (48, 52, 58)
# (the deck's edge, its stripe): plain colours, no brand's.
SCHEMES = ((WHITE, (176, 44, 40)), (WHITE, (36, 78, 140)), (WHITE, (44, 116, 76)), ((52, 60, 72), (214, 128, 44)),
           ((36, 78, 140), WHITE), (WHITE, (92, 96, 102)))
SIZE = 1024
_EDGE_PX = 32
_BOARD_PX, _PUMP_PX = (168, 382), (84, 164)


def _patches() -> dict[str, tuple[int, int, int, int]]:
    """Each patch's place in the texture, in pixels."""
    out = {f"edge_{k}": (0, k * _EDGE_PX, SIZE, (k + 1) * _EDGE_PX) for k in range(len(SCHEMES))}
    y = len(SCHEMES) * _EDGE_PX
    for k, name in enumerate(("post", "concrete", "deck")):
        out[name] = (k * 256, y, k * 256 + 256, y + 64)
    y += 64
    for k in range(len(SCHEMES)):
        out[f"board_{k}"] = (k * _BOARD_PX[0], y, (k + 1) * _BOARD_PX[0], y + _BOARD_PX[1])
        out[f"pump_{k}"] = (k * _PUMP_PX[0], y + _BOARD_PX[1], (k + 1) * _PUMP_PX[0], y + _BOARD_PX[1] + _PUMP_PX[1])
    return out


# In texture coordinates, two pixels in from each edge, so a neighbour's colour doesn't bleed in at a distance.
PATCHES = {name: tuple((v + (2 if k < 2 else -2)) / SIZE for k, v in enumerate(box)) for name, box in _patches().items()}


def texture() -> Image.Image:
    img = Image.new("RGB", (SIZE, SIZE), WHITE)
    draw = ImageDraw.Draw(img)
    at = _patches()
    for name, colour in (("post", GREY), ("concrete", (168, 166, 158)), ("deck", (206, 206, 200))):
        draw.rectangle(at[name], fill=colour)
    for k, (main, stripe) in enumerate(SCHEMES):
        x0, y0, x1, y1 = at[f"edge_{k}"]
        draw.rectangle((x0, y0, x1, y1 - 1), fill=main)
        draw.rectangle((x0, y0 + 18, x1, y1 - 7), fill=stripe)
        _board(draw, at[f"board_{k}"], main, stripe)
        _pump(draw, at[f"pump_{k}"], stripe)
    return img


def _board(draw, box, main, stripe) -> None:
    """A price board's face. The prices are made up."""
    x0, y0, x1, y1 = box
    draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill=DARK)
    head = stripe if stripe != WHITE else main
    draw.rectangle((x0, y0, x1 - 1, y0 + 78), fill=head)
    draw.text(((x0 + x1) / 2, y0 + 40), "FUEL", font=font(48), fill=WHITE, anchor="mm")
    for k, (name, price) in enumerate((("UNLEADED 91", "184.9"), ("PREMIUM 95", "199.9"), ("PREMIUM 98", "207.9"),
                                       ("DIESEL", "191.9"))):
        y = y0 + 84 + k * 74
        draw.text((x0 + 8, y + 12), name, font=font(15), fill=WHITE, anchor="lm")
        draw.text((x1 - 8, y + 45), price, font=font(42), fill=(250, 206, 92), anchor="rm")
        draw.line((x0 + 6, y + 71, x1 - 7, y + 71), fill=GREY, width=1)


def _pump(draw, box, stripe) -> None:
    x0, y0, x1, y1 = box
    draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill=WHITE)
    draw.rectangle((x0, y0, x1 - 1, y0 + 24), fill=stripe if stripe != WHITE else DARK)
    draw.rectangle((x0 + 14, y0 + 34, x1 - 15, y0 + 66), fill=DARK)
    draw.rectangle((x0 + 20, y0 + 40, x1 - 21, y0 + 50), fill=(150, 172, 150))
    for k, colour in enumerate(((60, 140, 80), (210, 180, 60), (180, 60, 50), (30, 30, 32))):
        x = x0 + 9 + k * 18
        draw.rectangle((x, y0 + 80, x + 11, y0 + 104), fill=colour)
        draw.line((x + 5, y0 + 104, x + 5, y0 + 142), fill=(30, 30, 32), width=3)
    draw.rectangle((x0, y1 - 14, x1 - 1, y1 - 1), fill=GREY)


def light_texture() -> Image.Image:
    return Image.new("RGB", (32, 32), (244, 246, 240))


def without(plan, clear: float):
    """A shed's `buildings.Plan` as an open roof's: its eaves at `clear`, one storey."""
    return replace(plan, storeys=1, storey_m=clear, ground_m=clear, raised=0.0, parapet=0.0)
