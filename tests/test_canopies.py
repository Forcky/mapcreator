"""Open roofs and petrol stations (`core.canopies`): which roofs they are, what stands under them, the paved ground, the
price board, and OSM's stations from the index."""

from dataclasses import replace

import numpy as np
import pytest
import shapely
from pyproj import Transformer

from mapcreator import config
from mapcreator.core import buildings as B
from mapcreator.core import canopies, grass, mesh, package, paved, validate
from mapcreator.core import centreline as cl
from mapcreator.core import section as sec
from mapcreator.core.scene import LocalFrame
from mapcreator.pipeline.mesh_stage import frame_for
from mapcreator.providers.base import LONLAT_CRS
from mapcreator.providers.osm import features, index
from mapcreator.regions import australia

E0, N0 = 500_000.0, 5_800_000.0
FRAME = LocalFrame(E0, N0, 0.0)


def box(x0, y0, x1, y1):
    return shapely.box(E0 + x0, N0 + y0, E0 + x1, N0 + y1)


def roof(x0, y0, x1, y1, tag="roof", **more):
    return B.from_osm_tags(box(x0, y0, x1, y1), {"building": tag, **more})


def flat(e, n):
    return np.full(np.shape(e), 10.0)


def built(bs, boards=(), ground=flat, **more):
    summary = {}
    meshes = B.building_meshes(bs, ground, FRAME, np.random.default_rng(1), summary=summary, boards=boards, **more)
    for m in meshes:
        m.validate()
    return meshes, summary


def heights(meshes, prefix):
    return np.concatenate([m.positions[:, 1] for m in meshes if m.name.startswith(prefix)])


# -- which roofs ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("tag", ["roof", "canopy", "carport"])
def test_a_roof_without_walls_is_an_open_roof_not_a_shed(tag):
    b = roof(0, 0, 6, 6, tag)
    assert b.kind == B.CANOPY
    meshes, summary = built([b])
    assert summary["open_roofs"] == 1 and summary["fuel_canopies"] == summary["pumps"] == 0
    # Only its gable ends are walls, over the eaves; what reaches the ground is its posts.
    assert min(heights(meshes, "BUILDING_WALL"), default=99) > 12.0
    assert heights(meshes, "BUILDING_OPEN").min() < 10.0


def test_the_roof_on_or_beside_a_mapped_station_is_its_canopy():
    on_ground, by_point, far, cage = roof(5, 5, 25, 15), roof(100, 0, 120, 10), roof(200, 0, 220, 10), roof(0, 0, 4, 4)
    house = B.from_osm_tags(box(30, 0, 40, 10), {"building": "house"})
    stations = [box(0, 0, 50, 30), shapely.Point(E0 + 130, N0 + 5), shapely.Point(E0 + 240, N0 + 5)]
    assert canopies.mark_fuel([on_ground, by_point, far, cage, house], stations) == 2
    assert [b.fuel for b in (on_ground, by_point, far, cage, house)] == [True, True, False, False, False]
    assert canopies.mark_fuel([on_ground], []) == canopies.mark_fuel([house], stations) == 0


def test_osm_s_open_roof_is_taken_over_a_source_that_calls_everything_a_building():
    shape = [(0, 0), (20, 0), (20, 10), (0, 10)]
    same, partly = (B.Building(shapely.Polygon([(E0 + x + dx, N0 + y) for x, y in shape]), "commercial") for dx in (0, 100))
    plain = B.Building(box(200, 0, 220, 10))
    osm = [(box(0, 0, 20, 10), {"building": "roof"}), (box(100, 0, 110.5, 10), {"building": "roof"}),
           (box(200, 0, 211, 10), {"building": "roof"})]
    assert B.join_osm([same, partly, plain], osm) == 1
    assert same.kind == B.CANOPY and same.osm
    # An awning over half of a building leaves it a building.
    assert partly.kind == "commercial" and plain.kind == "unknown"


# -- what stands under them ------------------------------------------------------------------------------------------------

def test_a_petrol_station_s_canopy_has_pumps_and_columns_and_a_car_fits_under_it():
    b = roof(0, 0, 30, 18)
    b.fuel = True
    meshes, summary = built([b])
    assert (summary["fuel_canopies"], summary["pumps"]) == (1, 6)  # two rows of three
    deck = heights(meshes, "BUILDING_ROOF")
    assert deck.min() == pytest.approx(10 + canopies.FUEL_CLEAR_M + canopies.FUEL_DECK_M, abs=1e-3)
    assert heights(meshes, "BUILDING_LIGHT").max() == pytest.approx(10 + canopies.FUEL_CLEAR_M - 0.02, abs=1e-3)
    assert {"canopy", "canopy_light"} <= set(B.materials_used(meshes))
    # The collider is the pumps and columns alone: a car drives between the rows.
    hit = next(m for m in meshes if m.name == "1WALL_BUILDINGS")
    north = -hit.positions[:, 2]
    assert not hit.renderable and not ((north > 5.5) & (north < 12.5)).any()


def test_every_pump_s_island_is_under_the_canopy_and_a_low_one_is_lifted_to_a_truck_s_height():
    turned = shapely.affinity.rotate(box(0, 0, 30, 12), 37)
    found = canopies.islands(turned)
    assert found and all(turned.contains(shapely.Point(m)) for m, *_ in found)
    assert found[0][2] and found[-1][2]  # a column by the first and the last
    low = B.Building(box(0, 0, 20, 10), B.CANOPY, height=3.0)
    low.fuel = True
    assert canopies.clear_height(low, False) == 3.8


def test_a_verandah_has_posts_on_its_outer_side_and_a_shop_s_awning_hangs():
    wall = box(0, 0, 20, 10)
    verandah = B.Building(box(0, 10, 20, 13), B.CANOPY)
    at = canopies.posts(verandah, wall)
    assert len(at) == 5 and (at[:, 1] > N0 + 12.5).all()
    assert not len(canopies.posts(verandah, wall, shop=True))
    assert len(canopies.posts(B.Building(box(0, 10, 20, 18), B.CANOPY), wall, shop=True))  # too deep to hang
    free = canopies.posts(B.Building(box(0, 0, 5, 5), B.CANOPY), None)
    assert len(free) == 4 and len(canopies.posts(B.Building(box(0, 0, 400, 300), B.CANOPY), None)) == canopies.MAX_POSTS
    house, shop = (B.Building(wall, k) for k in ("house", "commercial"))
    posts = [min(heights(built([w, verandah])[0], "BUILDING_OPEN")) for w in (house, shop)]
    assert posts[0] < 10.0 and posts[1] == pytest.approx(10 + canopies.AWNING_CLEAR_M, abs=1e-3)


def test_a_roof_over_a_building_isn_t_drawn_twice_and_every_other_building_stays_as_it_was():
    houses = [B.Building(box(40 * k, 0, 40 * k + 12, 9), "house") for k in range(4)]
    over = B.Building(box(1, 1, 11, 8), B.CANOPY)
    _, summary = built([*houses, over])
    assert summary["open_roofs"] == 0
    # An open roof takes the same draws as the shed it used to be, so its neighbours keep their looks.
    first = [B.Building(box(-30, 0, -24, 6), kind) for kind in (B.CANOPY, "structure")]
    a, b = ({m.name: m for m in built([f, *houses])[0] if "E0N0" in m.name and "WALL" in m.name} for f in first)
    assert a.keys() == b.keys() and all(np.array_equal(a[k].positions, b[k].positions) for k in a if k != "1WALL_BUILDINGS")


def test_posts_and_pumps_stand_on_a_slope():
    b = roof(0, 0, 30, 18)
    b.fuel = True
    meshes, _ = built([b], ground=lambda e, n: 10 + 0.05 * (np.asarray(e) - E0))
    assert heights(meshes, "BUILDING_LIGHT").min() > 11.5 + canopies.FUEL_CLEAR_M - 0.1  # clear of the high side
    assert heights(meshes, "BUILDING_OPEN").min() < 10.5


# -- the price board -------------------------------------------------------------------------------------------------------

def test_the_price_board_stands_on_the_station_s_ground_beside_the_road():
    road = np.column_stack([np.arange(-100, 101.0) + E0, np.full(201, N0)])
    clear = shapely.LineString(road).buffer(6.0)
    b = roof(-10, 20, 15, 35)
    station = box(-25, 4, 30, 45)
    assert canopies.mark_fuel([b], [station]) == 1
    (at, along, colour), = canopies.price_boards([station, shapely.Point(E0, N0 + 30)], [b], road, clear, [b.poly])
    assert station.contains(shapely.Point(at)) and 6.0 < at[1] - N0 < 9.0
    assert abs(along[0]) < 1e-6 and 0 <= colour < len(canopies.SCHEMES)  # its face to the traffic
    _, summary = built([b], [(at, along, colour)])
    assert summary["price_boards"] == 1
    # None without a canopy, on ground far from the road, or where the shop fills the space.
    assert canopies.price_boards([station], [], road, clear) == []
    assert canopies.price_boards([shapely.affinity.translate(station, 0, 90)], [b], road, clear) == []
    assert canopies.price_boards([station], [b], road, clear, [station]) == []


def test_the_textures_patches_are_apart_and_legible():
    img = canopies.texture()
    boxes = [shapely.box(*b) for b in canopies._patches().values()]
    assert all(b.within(shapely.box(0, 0, *img.size)) for b in boxes)
    assert shapely.area(shapely.union_all(boxes)) == sum(b.area for b in boxes)
    board = np.asarray(img.crop(canopies._patches()["board_0"]), float)
    assert board.std() > 40


def test_the_lights_under_the_canopy_glow_at_night_only():
    def ini(**more):
        return validate.ini_sections(package.ext_config_ini(grass_materials=["grass"], road_materials=["road"],
                                                            version="t", **more))

    lit = [s for _, s in ini(canopy_lights=True) if s.get("MATERIALS") == canopies.LIGHT]
    assert len(lit) == 1 and lit[0]["CONDITION"] == "NIGHT_SMOOTH" and lit[0]["VALUE_0_OFF"] == "0, 0, 0"
    assert not any(s.get("MATERIALS") == canopies.LIGHT for _, s in ini())


# -- its ground ------------------------------------------------------------------------------------------------------------

def test_the_forecourt_is_the_station_s_ground_or_a_lane_round_the_canopy():
    mapped, alone, shed = roof(5, 5, 25, 15), roof(100, 0, 120, 10), roof(200, 0, 210, 10)
    station = box(0, 0, 50, 30)
    canopies.mark_fuel([mapped, alone, shed], [station, shapely.Point(E0 + 110, N0 + 5)])
    yards = canopies.forecourts([station, shapely.Point(E0 + 110, N0 + 5)], [mapped, alone, shed])
    m = canopies.FORECOURT_M
    assert [g.bounds for g in yards] == [station.bounds, box(100 - m, -m, 120 + m, 10 + m).bounds]
    ground = paved.Roofs([], yards)
    at = np.array([[25.0, 20.0], [98.0, 5.0], [60.0, 10.0], [205.0, 5.0]]) + (E0, N0)
    assert ground.on_forecourt(at).tolist() == ground.paved(at).tolist() == [True, True, False, False]


def test_the_paving_ends_on_the_station_s_edge_in_the_terrain_and_beside_the_road():
    line = cl.smooth(np.column_stack([np.linspace(E0 - 300, E0 + 300, 60), np.full(60, N0)]))
    n = len(line.s)
    z, half = np.full(n, 10.0), np.full(n, 3.2)
    rb = mesh.build_ribbon(line.xy, z, line.heading, line.curvature, half, half, *sec.half_slopes(np.zeros(n)), flat)
    frame = frame_for(line.xy, z)
    yard = box(-20, 6, 25, 47)  # its near side is on the road's own ground, which reaches further out
    roofs = paved.Roofs([], [yard])
    gmap = grass.GroundMap([(box(-800, -800, 800, 800), grass.PASTURE)])
    gmap.paved = roofs.paved

    def terrain(**more):
        return mesh.terrain_meshes(rb, 200.0, flat, frame, ground=gmap.materials, classes=grass.MESHES,
                                   fold_skirt=True, **more)

    def paving(meshes):
        p = np.concatenate([m.positions[m.triangles] for m in meshes if m.material == "terrain_paved"]).astype(float)
        e, n, _ = frame.from_ac(p.reshape(-1, 3))
        faces = shapely.polygons(np.column_stack([e, n]).reshape(-1, 3, 2))
        return shapely.union_all(shapely.buffer(faces, 1e-3, join_style="mitre"))

    corridor, footprint = mesh.terrain_region(rb, 200.0)
    points = roofs.edge_points(corridor, footprint)
    assert len(points) and shapely.distance(shapely.points(points), yard.boundary).max() < 0.6
    before, after = paving(terrain()), paving(terrain(points=points, certain=roofs.on_forecourt))
    wrong = [shapely.area(p.symmetric_difference(yard)) for p in (before, after)]
    assert wrong[1] < 0.06 * yard.area and wrong[1] < wrong[0] / 2
    # Beside the road it ends along whole quads: no row of teeth, one a metre.
    teeth = [len(shapely.get_coordinates(p.simplify(0.1))) for p in (before, after)]
    assert teeth[1] <= 12 < teeth[0]


# -- the stations ----------------------------------------------------------------------------------------------------------

def _extract(path):
    to_lonlat = Transformer.from_crs(28355, LONLAT_CRS, always_xy=True)
    nodes, body = [], []

    def node(x, y, **tags):
        lon, lat = to_lonlat.transform(E0 + x, N0 + y)
        nodes.append(f'<node id="{len(nodes) + 1}" lon="{lon:.7f}" lat="{lat:.7f}">'
                     + "".join(f'<tag k="{k}" v="{v}"/>' for k, v in tags.items()) + "</node>")
        return len(nodes)

    def way(refs, **tags):
        body.append(f'<way id="{len(body) + 1}">' + "".join(f'<nd ref="{r}"/>' for r in refs)
                    + "".join(f'<tag k="{k}" v="{v}"/>' for k, v in tags.items()) + "</way>")

    node(0, 0, amenity="fuel", name="Example")
    node(50, 0, amenity="fuel", disused="yes")
    node(60, 0, amenity="fuel", aeroway="fuel")
    node(70, 0, amenity="cafe")
    ring = [node(*p) for p in ((200, 0), (240, 0), (240, 30), (200, 30))]
    way([*ring, ring[0]], amenity="fuel")
    way([node(-100, -20), node(300, -20)], highway="residential")
    path.write_text('<osm version="0.6">' + "".join(nodes + body) + "</osm>", encoding="utf-8")
    return path


def _settings(tmp_path, osm_index=""):
    return replace(config.load(), cache_dir=tmp_path, osm_index=str(osm_index))


def test_the_region_s_stations_are_those_a_car_can_use(tmp_path):
    out = tmp_path / "i.sqlite"
    assert index.build_index(_extract(tmp_path / "x.osm"), out, reader="xml")["fuel"] == 4
    bbox = (E0 - 500, N0 - 500, E0 + 500, N0 + 500)
    assert "name" not in features.query(out, "fuel", bbox, 28355)[0].tags
    region = australia(55)
    found = region.petrol_stations(bbox, _settings(tmp_path, out))
    assert sorted((g.geom_type, round(g.area, -1)) for g in found) == [("Point", 0), ("Polygon", 1200)]
    assert region.petrol_stations(bbox, _settings(tmp_path)) == []


def test_an_index_from_before_the_stations_gives_none(tmp_path, monkeypatch):
    out = tmp_path / "i.sqlite"
    with monkeypatch.context() as m:
        m.setattr(features, "KINDS", {k: v for k, v in features.KINDS.items() if k != "fuel"})
        index.build_index(_extract(tmp_path / "x.osm"), out, reader="xml")
    settings = _settings(tmp_path, out)
    assert australia(55).petrol_stations((E0 - 500, N0 - 500, E0 + 500, N0 + 500), settings) == []
