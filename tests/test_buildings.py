import numpy as np
import pytest
import shapely

from mapcreator.core import buildings as B
from mapcreator.core import facades
from mapcreator.core.scene import LocalFrame

E0, N0 = 500_000.0, 5_250_000.0
FRAME = LocalFrame(E0, N0, 0.0)
FLAT = staticmethod(lambda e, n: np.full(np.shape(e), 10.0))


def _ground(e, n):
    return np.full(np.shape(e), 10.0)


def _poly(coords, de=50.0, dn=50.0):
    return shapely.orient_polygons(shapely.Polygon([(E0 + de + x, N0 + dn + y) for x, y in coords]),
                                   exterior_cw=False)


L_SHAPE = [(0, 0), (16, 0), (16, 8), (7, 8), (7, 15), (0, 15)]
U_SHAPE = [(0, 0), (18, 0), (18, 12), (13, 12), (13, 5), (5, 5), (5, 12), (0, 12)]
PENTAGON = [(0, 0), (12, -2), (15, 7), (9, 12), (2, 10)]


def _plan_area(faces):
    a = np.array([f[:, :2] for f in faces])
    u, v = a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]
    return float(np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum() / 2)


@pytest.mark.parametrize("shape", [[(0, 0), (14, 0), (14, 9), (0, 9)], L_SHAPE, U_SHAPE, PENTAGON])
def test_a_hipped_roof_covers_its_footprint_exactly_once(shape):
    poly = _poly(shape, 0, 0)
    faces = B.hipped_faces(poly, np.radians(25), max_rise=99)
    assert _plan_area(faces) == pytest.approx(poly.area, rel=1e-6)
    assert min(f[:, 2].min() for f in faces) == pytest.approx(0.0)


def test_a_convex_hipped_roof_is_the_straight_skeletons():
    """Over a convex footprint the roof's height is the pitch times the distance to the nearest wall's line."""
    poly = _poly(PENTAGON, 0, 0)
    slope = np.tan(np.radians(25))
    faces = B.hipped_faces(poly, np.radians(25), max_rise=99)
    ring = np.asarray(poly.exterior.coords)
    rng = np.random.default_rng(0)
    x0, y0, x1, y1 = poly.bounds
    checked = 0
    for x, y in zip(rng.uniform(x0, x1, 300), rng.uniform(y0, y1, 300)):
        if not poly.contains(shapely.Point(x, y)):
            continue
        for f in faces:
            a, b, c = f[:, :2]
            lam = np.linalg.solve(np.array([b - a, c - a]).T, np.array([x, y]) - a)
            if lam.min() >= -1e-9 and lam.sum() <= 1 + 1e-9:
                h = f[0, 2] + lam[0] * (f[1, 2] - f[0, 2]) + lam[1] * (f[2, 2] - f[0, 2])
                d = min(abs((r1 - r0)[0] * (y - r0[1]) - (r1 - r0)[1] * (x - r0[0])) / np.linalg.norm(r1 - r0)
                        for r0, r1 in zip(ring[:-1], ring[1:]))
                assert h == pytest.approx(d * slope, abs=1e-6)
                checked += 1
                break
    assert checked > 100


def test_a_wide_roof_is_capped():
    faces = B.hipped_faces(_poly([(0, 0), (40, 0), (40, 30), (0, 30)], 0, 0), np.radians(25), max_rise=4.5)
    assert max(f[:, 2].max() for f in faces) == pytest.approx(4.5)


def test_an_l_shaped_house_gets_a_pitched_roof_not_a_lid():
    """The bug: every footprint that wasn't a near-rectangle had a flat roof at the walls' top, unseen from the road."""
    house = B.Building(_poly(L_SHAPE), "house")
    for seed in range(10):
        p = B.plan(house, np.random.default_rng(seed))
        assert p.roof == "hip" and p.overhang > 0
    meshes = B.building_meshes([house], _ground, FRAME, np.random.default_rng(1))
    roof = [m for m in meshes if m.name.startswith("BUILDING_ROOF")]
    assert roof
    top = max(float(m.positions[:, 1].max()) for m in roof)
    walls = [m for m in meshes if m.name.startswith("BUILDING_WALL")]
    eave = max(float(m.positions[:, 1].max()) for m in walls)
    assert top > eave + 1.0  # a ridge well above the eaves, seen from the street


def test_every_building_kind_draws_and_validates():
    shapes = [L_SHAPE, U_SHAPE, PENTAGON, [(0, 0), (12, 0), (12, 9), (0, 9)], [(0, 0), (60, 0), (60, 35), (0, 35)]]
    bs = [B.Building(_poly(s, 30 * i, 0), kind) for i, (s, kind) in
          enumerate((s, k) for k in B.KINDS for s in shapes)]
    for b in bs:
        b.coverage = 0.6
    summary = {}
    meshes = B.building_meshes(bs, _ground, FRAME, np.random.default_rng(2), summary=summary)
    for m in meshes:
        m.validate()
        assert np.allclose(np.linalg.norm(m.normals, axis=1), 1, atol=1e-5)
    assert sum(summary["roof"].values()) == len(bs)
    for name in B.materials_used(meshes):
        assert B.texture(name).size == {"canopy": (1024, 1024), "canopy_light": (32, 32)}.get(name, (facades.SIZE,) * 2)
    collider = next(m for m in meshes if m.name == "1WALL_BUILDINGS")
    assert not collider.renderable and collider.positions[:, 1].min() == pytest.approx(10.0 - B.SINK_M)


@pytest.mark.parametrize("wall", [w for w in B.BAY_M if w not in B.HOUSE_LOOKS and not w.startswith("base_")])
def test_the_foot_of_every_wall_can_be_drawn_out_down_a_slope(wall):
    """A shop's, an office's or a shed's base takes the texture's last rows, so they must all be the same: no bricks."""
    size = facades.SIZE
    foot = np.asarray(facades.draw(wall, B.BAY_M[wall]).convert("RGB"), float)[int(B.PLINTH_V[0] * size):]
    assert np.abs(foot - foot[-1]).max() <= 3


def test_walls_and_gable_ends_face_out_of_the_house():
    for seed in range(6):  # gables and hips both
        house = B.Building(_poly([(0, 0), (12, 0), (12, 8), (0, 8)]), "house")
        meshes = B.building_meshes([house], _ground, FRAME, np.random.default_rng(seed))
        for m in (m for m in meshes if m.name.startswith(("BUILDING_WALL", "1WALL"))):
            p, t = m.positions.astype(float), m.triangles
            centre = np.array([56.0, 0, -54.0])
            outward = p[t].mean(axis=1) - centre
            outward[:, 1] = 0
            winding = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
            assert ((winding * outward).sum(axis=1) > 0).all(), m.name


def test_roofs_face_up_and_soffits_down():
    house = B.Building(_poly(L_SHAPE), "house")
    meshes = B.building_meshes([house], _ground, FRAME, np.random.default_rng(1))
    for m in meshes:
        p, t = m.positions.astype(float), m.triangles
        winding = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
        if m.name.startswith("BUILDING_ROOF"):
            assert (winding[:, 1] > 0).all()
        if m.name.startswith("BUILDING_SOFFIT"):
            assert (winding[:, 1] < 0).all()


def test_storeys_follow_the_source_then_the_block():
    office = B.Building(_poly([(0, 0), (30, 0), (30, 25), (0, 25)]), "commercial", levels=12)
    p = B.plan(office, np.random.default_rng(0))
    assert p.storeys == 12 and p.roof == "flat" and p.parapet > 0
    assert p.eave_m == pytest.approx(B.STOREY_M["commercial"] * 12 + B.GROUND_EXTRA_M)
    tall = B.Building(office.poly, "commercial", height=40.0)
    assert B.plan(tall, np.random.default_rng(0)).eave_m == pytest.approx(40.0)
    cbd = [B.plan(B.Building(office.poly, "commercial", coverage=0.6), np.random.default_rng(s)).storeys
           for s in range(200)]
    town = [B.plan(B.Building(office.poly, "commercial", coverage=0.1), np.random.default_rng(s)).storeys
            for s in range(200)]
    assert min(cbd) >= 2 and np.mean(cbd) > 2.3 and max(cbd) >= 5 and max(town) <= 2


@pytest.mark.parametrize("kind", ["apartments", "unknown"])
@pytest.mark.parametrize("known", [{"levels": 7}, {"height": 22.0}, {"eave": 21.0, "height": 22.0}])
def test_a_tower_isnt_a_house_seven_storeys_tall(kind, known):
    block = _poly([(0, 0), (18, 0), (18, 16), (0, 16)])
    for seed in range(30):
        p = B.plan(B.Building(block, kind, coverage=0.2, **known), np.random.default_rng(seed))
        assert p.roof == "flat" and p.wall in B.OFFICE_WALLS and p.storeys >= 6
        low = B.plan(B.Building(block, kind, coverage=0.2, height=8.0), np.random.default_rng(seed))
        assert low.wall in B.HOUSE_WALLS and low.roof != "flat"


@pytest.mark.parametrize("w, d, notch, coverage, kind", [
    (6, 6, False, 0.2, "shed"), (12, 7, False, 0.2, "house"), (12, 7, False, 0.0, "shed"),
    (22, 16, False, 0.2, "house"), (28, 18, True, 0.2, "house"), (28, 18, False, 0.2, "commercial"),
    (28, 18, False, 0.05, "shed"), (32, 23, True, 0.0, "house"), (32, 23, True, 0.05, "civic"),
    (60, 40, False, 0.0, "shed"), (12, 7, False, 0.6, "commercial"), (6, 6, False, 0.6, "shed")])
def test_an_outline_nobody_named_is_guessed_from_its_size_shape_and_surroundings(w, d, notch, coverage, kind):
    outline = [(0, 0), (w, 0), (w, d), (0, d)]
    if notch:
        outline[2:3] = [(w, d / 2), (w / 2, d / 2), (w / 2, d)]
    b = B.Building(_poly(outline), coverage=coverage)
    assert B.guessed_kind(b, not notch) == kind


def test_a_tall_building_of_unknown_kind_is_no_shed():
    """Nine storeys on Canberra's Northbourne Avenue were a green tin shed (Dec 2026)."""
    block = _poly([(0, 0), (54, 0), (54, 25), (0, 25)])
    for b in (B.Building(block, levels=9, coverage=0.05), B.Building(block, height=30.0, coverage=0.15)):
        for p in (B.plan(b, np.random.default_rng(s)) for s in range(20)):
            assert p.wall in B.OFFICE_WALLS and p.roof == "flat" and p.storeys >= 8
    # A height alone means nothing on a farm (a silo's outline), and two storeys don't make a tower.
    assert B.guessed_kind(B.Building(block, height=30.0, coverage=0.01), True) == "shed"
    assert B.guessed_kind(B.Building(block, levels=2, coverage=0.05), True) == "shed"


def test_a_shed_with_floors_inside_is_one_hall():
    p = B.plan(B.Building(_poly([(0, 0), (30, 0), (30, 18), (0, 18)]), "shed", levels=3), np.random.default_rng(1))
    assert p.storeys == 1 and p.eave_m == pytest.approx(3 * B.STOREY_M["shed"])


def test_a_multi_storey_car_park_has_open_decks():
    deck = B.Building(_poly([(0, 0), (60, 0), (60, 32), (0, 32)]), "parking", levels=6)
    p = B.plan(deck, np.random.default_rng(1))
    assert (p.wall, p.street_wall, p.roof, p.storeys) == (B.CAR_PARK_WALL, B.CAR_PARK_WALL, "flat", 6)
    assert {m.material for m in B.building_meshes([deck], _ground, FRAME, np.random.default_rng(1))} >= {"wall_carpark"}
    wall = np.asarray(facades.draw("carpark", B.BAY_M["carpark"]).convert("L"), float)
    middle = wall[:, facades.SIZE // 2]
    assert middle[facades.SIZE // 3] < 60 < 150 < middle[int(0.8 * facades.SIZE)]  # the dark deck, the wall under it
    # OSM's "garage" with seven floors is one, and someone's double garage tagged as a car park isn't.
    small = _poly([(0, 0), (7, 0), (7, 6), (0, 6)])
    assert B.from_osm_tags(deck.poly, {"building": "garage", "building:levels": "7"}).kind == "parking"
    assert B.from_osm_tags(small, {"building": "garage", "building:levels": "2"}).kind == "shed"
    assert B.plan(B.from_osm_tags(small, {"building": "parking"}), np.random.default_rng(1)).wall in B.SHED_WALLS


def test_osm_s_less_common_kinds_are_known():
    """A pump house beside the road had a glass shopfront, and a mapped pavilion was guessed from its size."""
    hut, hall = _poly([(0, 0), (4, 0), (4, 3), (0, 3)]), _poly([(0, 0), (24, 0), (24, 14), (0, 14)])
    for said in ("service", "utility"):
        assert B.plan(B.from_osm_tags(hut, {"building": said}), np.random.default_rng(1)).street_wall in B.SHED_WALLS
    for said, kind in (("pavilion", "civic"), ("flats", "apartments"), ("motel", "commercial"), ("cottage", "house")):
        assert B.from_osm_tags(hall, {"building": said}).kind == kind


def test_a_warehouse_with_floors_has_windows_and_a_works_none():
    outline = _poly([(0, 0), (60, 0), (60, 32), (0, 32)])
    plans = {n: B.plan(B.Building(outline, "industrial", levels=n), np.random.default_rng(1)) for n in (1, 2, 6)}
    assert plans[6].wall in B.OFFICE_WALLS and plans[6].storeys == 6
    assert plans[1].wall in B.FACTORY_WALLS and plans[2].wall in B.FACTORY_WALLS and plans[2].storeys == 1


def test_a_farm_s_big_shed_is_not_an_office():
    """OSM names few farm buildings: one was a glass tower in a paddock (Glen Huon Road, Dec 2026)."""
    barn = _poly([(0, 0), (30, 0), (30, 18), (0, 18)])
    for kind in ("unknown", "commercial"):
        plans = [B.plan(B.Building(barn, kind, coverage=0.01), np.random.default_rng(s)) for s in range(60)]
        assert {p.roof for p in plans} == {"gable"} and {p.storeys for p in plans} == {1}
        assert {p.wall for p in plans} | {p.street_wall for p in plans} <= {*B.SHED_WALLS, *B.FACTORY_WALLS}
    # A motel is long and narrow, and what the source says of a building's height stands.
    motel = B.Building(_poly([(0, 0), (40, 0), (40, 8), (0, 8)]), "commercial", coverage=0.01)
    assert {B.plan(motel, np.random.default_rng(s)).street_wall for s in range(20)} == {B.SHOPFRONT}
    # No glass walls in the country, whatever it is.
    hall = [B.plan(B.Building(_poly(U_SHAPE), "civic", coverage=0.01), np.random.default_rng(s)) for s in range(200)]
    assert "office_glass" not in {p.wall for p in hall}


def test_a_house_18_m_wide_keeps_its_pitched_roof():
    p = B.plan(B.Building(_poly([(0, 0), (26, 0), (26, 18), (0, 18)]), "house", coverage=0.1), np.random.default_rng(3))
    assert p.roof != "flat" and p.wall in B.HOUSE_WALLS and p.storeys <= 2


def test_plan_takes_the_same_draws_whatever_it_draws():
    for kind in B.KINDS:
        a, b = np.random.default_rng(9), np.random.default_rng(9)
        B.plan(B.Building(_poly(U_SHAPE), kind), a)
        b.random(B.DRAWS)
        assert a.random() == b.random()


def test_osm_levels_join_the_footprint_they_cover():
    a = B.Building(_poly([(0, 0), (20, 0), (20, 20), (0, 20)]), "commercial")
    c = B.Building(_poly([(0, 0), (20, 0), (20, 20), (0, 20)], 100, 0), "house")
    over_a = (_poly([(0.5, 0.3), (20.4, 0.3), (20.4, 19.8), (0.5, 19.8)]), {"building": "office",
                                                                           "building:levels": "7"})
    beside_c = (_poly([(18, 0), (30, 0), (30, 20), (18, 20)], 100, 0), {"building": "yes", "building:levels": "5"})
    assert B.join_osm([a, c], [over_a, beside_c]) == 1
    assert a.levels == 7 and a.osm and a.kind == "commercial"
    assert c.levels is None and not c.osm  # a neighbour's levels don't move across


@pytest.mark.parametrize("tags,kind,levels,height,roof", [
    ({"building": "house"}, "house", None, None, None),
    ({"building": "retail", "building:levels": "3;4"}, "commercial", 3.0, None, None),
    ({"building": "yes", "height": "42 m", "roof:shape": "hipped"}, "unknown", None, 42.0, "hip"),
    ({"building": "warehouse", "height": "30 ft"}, "industrial", None, None, None),
])
def test_osm_tags(tags, kind, levels, height, roof):
    b = B.from_osm_tags(_poly(L_SHAPE), tags)
    assert (b.kind, b.levels, b.height, b.roof) == (kind, levels, height, roof)


def test_a_building_on_a_street_circuit_is_cut_back_not_left_out():
    road = shapely.LineString([(0, 0), (200, 0)]).buffer(7.0, cap_style="flat")
    front, clear = shapely.box(20, 5, 60, 40), shapely.box(80, 10, 100, 30)
    over = shapely.box(120, -30, 160, 30)  # above a tunnel of the road's
    kiosk = shapely.box(170, 4, 175, 9)
    got = B.cut_back([B.Building(p, levels=6) for p in (front, clear, over, kiosk)], road)
    assert len(got) == 4 and all(b.levels == 6 for b in got)  # the front, the clear one, and two halves; not the kiosk
    assert got[1].poly is clear
    assert not any(b.poly.intersects(road) for b in got)
    assert got[0].poly.area > 0.9 * front.area
    line = np.array([(0.0, 0.0), (200.0, 0.0)])
    assert len(B.select(got, line, road, 300.0)) == 4 and len(B.select([B.Building(front)], line, road, 300.0)) == 0


def test_select_counts_how_built_up_each_block_is():
    centre = np.array([[E0, N0], [E0 + 1000, N0]])
    clear = shapely.LineString(centre).buffer(5)
    dense = [B.Building(_poly([(0, 0), (9, 0), (9, 9), (0, 9)], 300 + 10 * i, 20 + 10 * j))
             for i in range(12) for j in range(12)]
    sparse = [B.Building(_poly([(0, 0), (9, 0), (9, 9), (0, 9)], 700 + 40 * i, 20)) for i in range(4)]
    kept = B.select(dense + sparse, centre, clear, 600)
    assert len(kept) == len(dense) + len(sparse)
    assert np.median([b.coverage for b in kept[:144]]) > B.CBD_COVERAGE
    assert max(b.coverage for b in kept[144:]) < 0.1


def test_meshes_are_grouped_by_cell():
    far = [B.Building(_poly([(0, 0), (12, 0), (12, 9), (0, 9)], de, 0), "house") for de in (50, 1300)]
    names = {m.name for m in B.building_meshes(far, _ground, FRAME, np.random.default_rng(1))}
    cells = {n.rsplit("_", 1)[1] for n in names if n.startswith("BUILDING_WALL")}
    assert cells == {"E0N0", "E2N0"}


def test_a_gable_roof_covers_its_footprint():
    """A bug found in game: the gable's slopes were joined to the ridge end for end, so each was a bow-tie and a
    quarter of the roof was missing."""
    for seed in range(20):
        house = B.Building(_poly([(0, 0), (12, 0), (12, 8), (0, 8)]), "shed")  # a rectangular shed is always gabled
        p = B.plan(house, np.random.default_rng(seed))
        assert p.roof == "gable"
        roof = [m for m in B.building_meshes([house], _ground, FRAME, np.random.default_rng(seed))
                if m.name.startswith("BUILDING_ROOF")]
        tri = np.concatenate([m.positions[m.triangles] for m in roof]).astype(float)[:, :, [0, 2]]
        plan_area = shapely.union_all([shapely.Polygon(t) for t in tri]).area  # overlaps count once
        assert plan_area == pytest.approx((12 + 2 * p.overhang) * 8, rel=1e-3) or plan_area == pytest.approx(
            12 * (8 + 2 * p.overhang), rel=1e-3)


def test_a_big_building_alone_is_not_a_cbd():
    """A school alone among houses covers most of its own disc; its coverage counts only its neighbours."""
    centre = np.array([[E0, N0], [E0 + 1000, N0]])
    school = B.Building(_poly([(0, 0), (70, 0), (70, 50), (0, 50)], 300, 30), "civic")
    houses = [B.Building(_poly([(0, 0), (12, 0), (12, 9), (0, 9)], 250 + 30 * i, 120), "house") for i in range(6)]
    kept = B.select([school, *houses], centre, shapely.LineString(centre).buffer(5), 600)
    assert kept[0].coverage < 0.15


def test_only_buildings_near_the_road_get_colliders():
    near = B.Building(_poly([(0, 0), (12, 0), (12, 9), (0, 9)], 0, 20), "house")
    far = B.Building(_poly([(0, 0), (12, 0), (12, 9), (0, 9)], 0, 200), "house")
    centre = np.array([[E0 - 100, N0], [E0 + 100, N0]])
    meshes = B.building_meshes([near, far], _ground, FRAME, np.random.default_rng(1), centre_xy=centre)
    collider = next(m for m in meshes if m.name == "1WALL_BUILDINGS")
    north = FRAME.from_ac(collider.positions)[1]
    assert north.max() < N0 + 40


# A footprint GEOS can't build a hipped roof on: repeated corners make the skeleton's offsets self-touch
# ("TopologyException: side location conflict"; on 21 Dec 2026 a live build died the same way on "Unable to find a
# convex corner").
DEGENERATE = [(0, 2), (0, 2), (-3, 5), (-4, 1), (-1, -1), (-3, -4), (0, -6), (2, -4), (2, -4)]


def test_roofs_built_together_are_the_roofs_built_alone():
    polys = [_poly(shape, 40.0 * k, 7.3 * k) for k, shape in enumerate([L_SHAPE, U_SHAPE, PENTAGON, DEGENERATE] * 3)]
    pitch, overhang = [0.3 + 0.02 * k for k in range(len(polys))], [0.0 if k % 5 == 0 else 0.45 for k in range(len(polys))]
    together = B.hips(polys, pitch, overhang)
    for poly, p, o, hip in zip(polys, pitch, overhang, together):
        alone, = B.hips([poly], [p], [o])
        assert (hip is None) == (alone is None)
        if hip is not None:
            assert np.array_equal(hip.faces, alone.faces) and np.array_equal(hip.soffit, alone.soffit)
    assert sum(h is not None for h in together) >= 9
    assert B.hips([], [], []) == []


def test_a_footprint_geos_cannot_skeletonise_raises_in_hipped_faces():
    from shapely.errors import GEOSException
    poly = shapely.orient_polygons(shapely.Polygon(DEGENERATE), exterior_cw=False)
    with pytest.raises(GEOSException):
        B.hipped_faces(poly, np.radians(30), B.MAX_RISE_M)


def test_a_ridge_that_ends_in_a_sliver_closes_the_roof():
    """A building in Southport, Queensland (Queensland's measured buildings, moved to an origin of its own), whose last two
    offsets were both slivers too thin to have an outline: the build died on it, 27 Dec 2026."""
    poly = shapely.orient_polygons(shapely.Polygon([(0.757, 8.76), (0.106, 2.428), (23.162, 0.087), (24.863, 16.812),
                                                    (0.968, 19.233), (-0.093, 8.85)]), exterior_cw=False)
    faces = B.hipped_faces(poly, 0.5148722898458415, 4.754597845533107)
    assert _plan_area(faces) == pytest.approx(poly.area, rel=1e-6)


def test_a_hipped_roof_geos_cannot_build_falls_back_to_flat(monkeypatch):
    from shapely.errors import GEOSException

    house = B.Building(_poly(L_SHAPE), "house")
    build = B._hips

    def boom(polys, *a):
        if shapely.contains(polys, house.poly).any():
            raise GEOSException("IllegalStateException: Unable to find a convex corner")
        return build(polys, *a)

    monkeypatch.setattr(B, "_hips", boom)
    others = [_poly(U_SHAPE, 100, 0), _poly(PENTAGON, 150, 0)]
    built = B.hips([others[0], house.poly, others[1]], [0.4] * 3, [0.45] * 3)
    assert [h is None for h in built] == [False, True, False]  # one bad footprint leaves the rest of its batch alone
    summary = {}
    meshes = B.building_meshes([house], _ground, FRAME, np.random.default_rng(1), summary=summary)
    assert summary["roof_fallback"] == 1 and summary["roof_skipped"] == 0
    roof = [m for m in meshes if m.name.startswith("BUILDING_ROOF")]
    assert roof
    for m in meshes:
        m.validate()
    walls = [m for m in meshes if m.name.startswith("BUILDING_WALL")]
    eave = max(float(m.positions[:, 1].max()) for m in walls)
    assert max(float(m.positions[:, 1].max()) for m in roof) == pytest.approx(eave, abs=1e-3)  # a flat lid



NOTCHED = [(0, 0), (14, 0), (14, 6), (12.5, 6), (12.5, 9), (0, 9)]  # 96% of its rectangle: a gable, set back at one end


def _triangles(meshes, prefix):
    return np.concatenate([m.positions[m.triangles] for m in meshes if m.name.startswith(prefix)]).astype(float)


def test_every_wall_of_a_notched_gable_reaches_the_roof_over_it():
    """In game (Paddington, Dec 2026) a set-back gable end had its triangle on the rectangle's end, clear of the wall."""
    house = B.Building(_poly(NOTCHED), "shed")
    assert B.plan(house, np.random.default_rng(0)).roof == "gable"
    meshes = B.building_meshes([house], _ground, FRAME, np.random.default_rng(0))
    walls, roof = _triangles(meshes, "BUILDING_WALL"), _triangles(meshes, "BUILDING_ROOF")
    ring = shapely.transform(house.poly.exterior, lambda xy: xy - [E0, N0])
    corners = walls.reshape(-1, 3)
    assert shapely.distance(ring, shapely.points(corners[:, 0], -corners[:, 2])).max() < 1e-3  # none hangs off a wall

    def top(x, z, tris):
        best = -np.inf
        for a, b, c in tris:
            m = np.array([(b - a)[[0, 2]], (c - a)[[0, 2]]]).T
            if abs(np.linalg.det(m)) > 1e-9:
                r, q = np.linalg.solve(m, np.array([x, z]) - a[[0, 2]])
                if min(r, q) >= -1e-3 and r + q <= 1.001:
                    best = max(best, a[1] + r * (b - a)[1] + q * (c - a)[1])
        return best

    for x, y in ((12.5, 7.0), (12.5, 8.0), (13.3, 6.0), (14.0, 3.0), (0.0, 4.4)):
        e, z = 50.0 + x, -(50.0 + y)
        near = [t for t in walls if np.hypot(*(np.array([[e, z]]) - t[:, [0, 2]]).T).min() < 20]
        up = max(_on_wall(e, z, t) for t in near)
        assert up == pytest.approx(top(e, z, roof), abs=0.02)


def _on_wall(e, z, t):
    """The highest an upright triangle reaches over a point on its line; -inf off it."""
    best = -np.inf
    for i in range(3):
        a, b = t[i], t[(i + 1) % 3]
        d = (b - a)[[0, 2]]
        length = float(d @ d)
        if length < 1e-9:
            continue
        f = float((np.array([e, z]) - a[[0, 2]]) @ d / length)
        if -1e-6 <= f <= 1 + 1e-6 and np.hypot(*(a[[0, 2]] + f * d - [e, z])) < 1e-3:
            best = max(best, a[1] + f * (b - a)[1])
    return best


def test_a_house_on_a_steep_slope_has_storeys_under_its_floor_not_a_blank_tower():
    def hill(e, n):
        return np.asarray(n, float) - N0  # 1 in 1

    house = B.Building(_poly([(0, 0), (12, 0), (12, 9), (0, 9)]), "house", height=6.0, eave=3.0)
    meshes = [m for m in B.building_meshes([house], hill, FRAME, np.random.default_rng(3))
              if m.name.startswith("BUILDING_WALL")]
    plain = np.concatenate([np.full(len(m.triangles), m.material == f"wall_{B.BASE}") for m in meshes])
    bases = np.concatenate([m.positions[m.triangles] for m in meshes])[plain]
    shows = bases[:, :, 1].max(axis=1) + bases[:, :, 2].max(axis=1)  # over the lowest ground under each: 1 in 1
    assert shows.max() < 3.3 + 4.5  # a storey and a window bay's own fall; 9 m and more before
    windows = np.concatenate([m.positions[m.triangles] for m in meshes])[~plain]
    foot = np.array([[t[:, 0].mean(), t[:, 1].min(), -t[:, 2].max()] for t in windows])
    assert (foot[:, 1] >= foot[:, 2] - 1e-3).all()  # and none of a storey is in the hill


def test_a_base_is_whole_courses_of_brick_but_a_shop_s_low_one_and_a_shed_s_are_the_wall_s_own_band():
    def bases(kind, fall):
        house = B.Building(_poly([(0, 0), (12, 0), (12, 9), (0, 9)]), kind)
        return [m for m in B.building_meshes([house], lambda e, n: (np.asarray(n, float) - N0) * fall, FRAME,
                                             np.random.default_rng(3)) if m.material == f"wall_{B.BASE}"]

    steep, = bases("house", 0.2)
    metres = np.ptp(steep.positions, axis=0) / np.array([12.0, 1.0, 9.0])  # the walls' lengths and the base's height
    assert metres[[0, 2]] == pytest.approx([1.0, 1.0])
    assert np.ptp(steep.uvs[:, 1]) * B.BASE_COURSES_M == pytest.approx(metres[1], abs=1e-3)
    assert bases("commercial", 0.2) and not bases("commercial", 0.0) and not bases("shed", 0.2)


@pytest.mark.parametrize("look", B.PLAIN)
def test_gables_parapets_and_short_walls_have_the_wall_s_own_bricks(look):
    # Their bricks came out three times as big and the gables' smeared up to a point (Newtown and Brunswick, Dec 2026).
    assert B._face(look, 0.45) == (f"plain_{look}", 0.45 / B.BAY_M[look]) and B._face(look, B.BAY_M[look]) == (look, 1.0)
    p = B.Plan(1, 3.0, 3.0, "gable", 0.5, 0.0, 0.0, look, look, "zincalume")
    ring = np.array([(0, 0), (9, 0), (9, 6), (0, 6)], float) + [E0, N0]
    faces = {}

    def group(kind, material):
        return faces.setdefault(material, B._Builder())

    def ac(e, n, h):
        return np.array([e - E0, h, N0 - n])

    B._gable(group("roof", "x"), group("wall", B._plain(look)), group("soffit", "y"), shapely.Polygon(ring), 3.0, p,
             lambda e, n, h: (e - E0, h, N0 - n), lambda x, y, z: np.array([x, z, -y]))
    B._parapet(ring, 3.0, 4.2, p, group, ac, lambda x, y, z: np.array([x, z, -y]))
    m = faces[f"plain_{look}"].mesh("x", "y")
    up, v = m.positions[:, 1], m.uvs[:, 1]
    tall = np.ptp(up[m.triangles], axis=1)
    assert np.ptp(v[m.triangles], axis=1)[tall > 0.1] == pytest.approx(tall[tall > 0.1] / p.storey_m)
    plain, wall = (np.asarray(B.texture(f"wall_{x}{look}")).astype(int) for x in ("plain_", ""))
    most = 190 if look == "half_timbered" else 160  # its beams are darker beside the plaster than any brick by its mortar
    assert (plain[:4] == wall[:4]).all() and (plain[128] != wall[128]).any() and np.ptp(plain[128], axis=0).max() < most


def test_a_floor_stands_over_the_ground_as_drawn_beside_the_road():
    house = B.Building(_poly([(0, 0), (12, 0), (12, 9), (0, 9)]), "house")

    def floors(drawn):
        walls = [m for m in B.building_meshes([house], _ground, FRAME, np.random.default_rng(3), drawn_ground=drawn)
                 if m.name.startswith("BUILDING_WALL")]
        return max(m.positions[(m.material == f"wall_{B.BASE}") | np.isclose(m.uvs[:, 1], B.PLINTH_V[0]), 1].max(initial=-np.inf)
                   for m in walls)

    assert floors(lambda e, n: _ground(e, n) + 1.0) == pytest.approx(floors(None) + 1.0, abs=1e-3)
    assert floors(lambda e, n: np.full(np.shape(e), np.nan)) == floors(None)


def test_a_shop_s_floor_is_the_street_s_and_a_house_s_the_highest_ground_round_it():
    # A flat street along the front, and the ground rising out the back (a CBD block in Geelong, Dec 2026).
    def rises(by):
        return lambda e, n: np.clip((np.asarray(n, float) - N0 - 54.0) / 5.0, 0.0, 1.0) * by

    def window_foot(kind, by, street_n=-10.0, levels=1):
        b = B.Building(_poly([(0, 0), (12, 0), (12, 9), (0, 9)]), kind, levels=levels)
        street = np.array([[E0, N0 + 50.0 + street_n], [E0 + 110.0, N0 + 50.0 + street_n]])
        walls = [m for m in B.building_meshes([b], rises(by), FRAME, np.random.default_rng(3), centre_xy=street)
                 if m.name.startswith("BUILDING_WALL") and m.material != f"wall_{B.BASE}"]
        faces = np.concatenate([m.positions[m.triangles] for m in walls])
        v = np.concatenate([m.uvs[m.triangles][:, :, 1] for m in walls])
        front = np.abs(faces[:, :, 2].min(axis=1) - faces[:, :, 2].max(axis=1)) < 1e-6
        return faces[front & (faces[:, 0, 2] > -50.5) & (v.min(axis=1) < 0.5)][:, :, 1].min()

    assert window_foot("commercial", 1.5) == pytest.approx(0.0, abs=0.01)
    wall = B.plan(B.Building(_poly([(0, 0), (12, 0), (12, 9), (0, 9)]), "commercial", levels=1), np.random.default_rng(3)).eave_m
    assert window_foot("commercial", 6.0) == pytest.approx(6.0 - max(B.SUNK_M, wall - B.WALL_LEFT_M), abs=0.01)
    # Three storeys on a street cut into a hill (Hobart, Dec 2026: on 2.6 m of brick before).
    assert window_foot("commercial", 6.0, levels=3) == pytest.approx(0.0, abs=0.01)
    assert window_foot("commercial", 1.5, street_n=-B.FRONT_M - 5.0) == pytest.approx(1.5, abs=0.01)
    assert window_foot("house", 1.5) == pytest.approx(1.5, abs=0.01)


def test_a_shop_s_floor_is_the_same_as_from_every_wall_s_way_to_the_whole_road():
    rng = np.random.default_rng(11)
    road = np.cumsum(rng.normal([4.0, 0.0], 3.0, (400, 2)), axis=0)
    stretches = shapely.STRtree(shapely.linestrings(np.stack([road[:-1], road[1:]], axis=1)))
    beside = 0
    for _ in range(300):
        along = road[rng.integers(len(road))] + rng.normal(0.0, 25.0, 2) + rng.uniform(-9.0, 9.0, (40, 2))
        shown = np.where(rng.random(40) < 0.1, np.nan, rng.uniform(0.0, 4.0, 40))
        off = shapely.distance(shapely.LineString(road), shapely.points(along))
        floor = expected = float(np.nanmax(shown))
        if off.min() <= B.FRONT_M:
            beside += 1
            expected = max(np.nanmax(shown[off <= off.min() + B.FRONT_DEEP_M], initial=-np.inf), floor - B.SUNK_M)
            if np.isnan(shown[off <= off.min() + B.FRONT_DEEP_M]).all():
                expected = floor
        assert B._street_floor(along, shown, floor, stretches) == expected
    assert 100 < beside < 300


def test_the_ground_beside_a_road_on_a_bank_is_the_road_s_easing_down():
    from mapcreator.core import mesh

    n = 101
    xy = np.column_stack([np.arange(n, dtype=float), np.zeros(n)])
    sec = {k: np.full(n, 3.0) for k in ("half_left", "half_right")} | {k: np.zeros(n) for k in ("slope_left", "slope_right")}
    ground = mesh.beside_road(xy, np.full(n, 1.5), np.zeros(n), sec, None, lambda e, m: np.zeros(np.shape(e)))
    h = ground(np.full(4, 50.0), np.array([5.0, 8.0, 12.0, 30.0]))
    assert h[0] == pytest.approx(1.38, abs=0.02) and h[0] > h[1] > h[2] > 0 and h[3] == 0


def test_two_meshes_can_be_made_of_one_builder_s_faces_until_it_lets_go():
    b = B._Builder()
    for i in range(200):  # past SETTLE, so some faces are in arrays already and some aren't
        b.quad((i, 0, 0), (i + 1, 0, 0), (i + 1, 3, 0), (i, 3, 0), (0, 0, 2.0), [(0, 1), (1, 1), (1, 0), (0, 0)])
    drawn, solid = b.mesh("PIT_WALL", "walls"), b.mesh("1WALL_PITWALL", "walls", renderable=False, last=True)
    assert np.array_equal(drawn.positions, solid.positions) and np.array_equal(drawn.triangles, solid.triangles)
    assert np.array_equal(drawn.normals, solid.normals) and len(drawn.triangles) == 400 and not b.done
