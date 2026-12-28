"""Railway and tram platforms where they're mapped (`core.platforms`): where they stand, how high, the ground under them, their
meshes, and OSM's from the index."""

from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from mapcreator.core import platforms as pf
from mapcreator.core import rail_ground, railways
from mapcreator.core.scene import LocalFrame
from mapcreator.pipeline import mesh_stage
from mapcreator.providers.osm import platforms as osm
from mapcreator.regions import TASMANIA, australia
from mapcreator.regions.new_zealand import NEW_ZEALAND

ROUTE = np.column_stack([np.arange(0, 601.0, 5.0), np.zeros(121)])
HALF = np.full(len(ROUTE), 5.0)
ROAD = shapely.box(0, -5, 600, 5)
FRAME = LocalFrame(0.0, 0.0, 0.0)
BED = 10.0 + railways.BED_LIFT_M


class Dem:
    """Level ground, but for the platform the height model took for ground."""

    use_fine = True

    def __init__(self, top=11.3, box=(200.0, 41.5, 360.0, 46.0)):
        self.top, self.box = top, box

    def sample(self, x, y):
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        x0, y0, x1, y1 = self.box
        return np.where((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1), self.top, 10.0)


def track(y=40.0, way=1, railway="rail", bridge=False, x0=0.0, x1=600.0, y1=None):
    return {"way_id": way, "railway": railway, "gauge_m": 1.435, "bridge": bridge, "xy": [[x0, y], [x1, y if y1 is None else y1]]}


def doc(*tracks):
    return {"lines": [[t] for t in tracks], "meets": []}


def plan(*found, tracks=None, sample=None, road=ROAD):
    return pf.plan(list(found), doc(*(tracks or [track()])), sample or Dem(box=(0, 0, 0, 0)).sample, ROUTE, road)


SIDE = pf.Found(shapely.box(200, 41.0, 360, 45.0))  # mapped 1 m from the track's middle


def flat(h):
    return lambda e, n: np.full(np.shape(e), h)


def road_on(*boxes, h=10.0):
    """The roads as drawn: `h` high in the boxes, none elsewhere."""
    return lambda e, n: np.where(shapely.contains_xy(shapely.union_all(boxes), e, n), h, np.nan)


def build(planned, bed=BED, ground=10.0, road=None, **kw):
    return pf.build(planned, FRAME, flat(bed), flat(ground), road or road_on(ROAD), ROUTE, **kw)


def heights(meshes, material):
    return np.concatenate([m.positions[:, 1] for m in meshes if m.material == material])


def test_one_is_cut_back_from_the_track_and_stands_at_its_height_over_the_rails():
    (p,), stats = plan(SIDE)
    assert p.shape.bounds == pytest.approx((200, 40 + pf.EDGE_M, 360, 45), abs=0.01)
    assert p.top(280.0, 43.0) == pytest.approx(10.0 + pf.ON_BED_M + pf.RAIL_RISE_M)
    assert stats == {"left_out": {}}
    assert p.edges.length == pytest.approx(160.0, abs=0.1) and p.edges.bounds[1] == pytest.approx(40 + pf.EDGE_M)


def test_one_between_two_tracks_has_an_edge_on_each_and_stands_between_their_levels():
    island = pf.Found(shapely.box(200, 41.7, 360, 46.3))
    ground = lambda e, n: 10.0 + 0.2 * (np.asarray(n, float) > 44.0)  # noqa: E731
    (p,), _ = plan(island, tracks=[track(40.0, 1), track(48.0, 2)], sample=ground)
    assert p.edges.length == pytest.approx(320.0, abs=0.1)
    assert p.top(280.0, 44.0) == pytest.approx(10.1 + pf.ON_BED_M + pf.RAIL_RISE_M, abs=0.01)


def test_a_narrow_ones_back_has_no_strip():
    (p,), _ = plan(pf.Found(shapely.box(200, 41.7, 360, 43.2)))
    assert p.edges.length == pytest.approx(160.0, abs=0.1) and p.edges.bounds[3] == pytest.approx(41.7)


def test_it_follows_its_tracks_grade():
    hill = lambda e, n: 10.0 + 0.01 * np.asarray(e, float)  # noqa: E731
    (p,), _ = plan(SIDE, sample=hill)
    x = np.linspace(215.0, 345.0, 27)
    np.testing.assert_allclose(p.top(x, np.full(27, 43.0)), 10.0 + 0.01 * x + pf.ON_BED_M + pf.RAIL_RISE_M, atol=0.02)


@pytest.mark.parametrize("tracks", [[track(60.0)], [track(bridge=True)]], ids=["none near", "on a viaduct"])
def test_one_with_no_track_on_the_ground_beside_it_is_left_out(tracks):
    planned, stats = plan(SIDE, tracks=tracks)
    assert planned == [] and sum(stats["left_out"].values()) == 1


def test_one_between_tracks_a_storey_apart_is_left_out():
    storey = lambda e, n: 10.0 + 5.0 * (np.asarray(n, float) > 44.0)  # noqa: E731
    planned, stats = plan(pf.Found(shapely.box(200, 41.7, 360, 46.3)), tracks=[track(40.0, 1), track(48.0, 2)], sample=storey)
    assert planned == [] and stats["left_out"] == {"no_track": 1}


def test_none_stands_on_the_road():
    near, on = pf.Found(shapely.box(200, 2.0, 360, 9.0)), pf.Found(shapely.box(400, 1.0, 500, 6.0))
    planned, stats = plan(near, on, tracks=[track(11.0)])
    # 60 in 100 of the first is off the road, and little of the second.
    assert stats["left_out"] == {"on_a_track_or_road": 2}
    (p,), _ = plan(pf.Found(shapely.box(200, 4.0, 360, 9.0)), tracks=[track(11.0)])
    assert p.shape.bounds[1] == pytest.approx(5.0 + pf.ROAD_CLEAR_M, abs=0.01)


def test_nor_on_a_side_road_as_drawn():
    planned, _ = plan(SIDE)
    street = shapely.box(230, 0, 236, 80)
    built = build(planned, road=road_on(street))
    x = np.concatenate([m.positions[m.triangles].reshape(-1, 3, 3)[:, :, 0] for m in built.meshes])
    assert not ((x.min(axis=1) < 236.0) & (x.max(axis=1) > 230.0)).any()
    assert built.stats["rail"] == 2
    assert build(planned, road=road_on(shapely.box(200, 30, 300, 50))).stats == {"on_a_road": 1}
    assert build(planned, road=road_on(street, h=16.0)).stats["rail"] == 1  # a bridge goes over


def test_two_mapped_over_each_other_are_one():
    below = pf.Found(shapely.box(210, 41.0, 350, 45.0), level=-1.0)
    planned, stats = plan(below, SIDE)
    assert [p.found.level for p in planned] == [0.0] and stats["left_out"] == {"in_the_way": 1}


def test_a_line_is_given_a_width_away_from_its_track():
    (p,), _ = plan(pf.Found(shapely.LineString([(200, 41.5), (360, 41.5)])))
    assert p.shape.bounds == pytest.approx((200, 40 + pf.EDGE_M, 360, 40 + pf.EDGE_M + pf.LINE_WIDTH_M), abs=0.02)


def test_the_ground_under_one_is_its_tracks_bed_and_the_roads_own_isnt_touched():
    dem = Dem()
    level = rail_ground.level(dem, doc(track()), ROUTE, HALF, 700.0)
    planned, _ = pf.plan([SIDE], doc(track()), level.sample, ROUTE, ROAD)
    ground = pf.Ground(level, planned, ROUTE, HALF)
    x = np.linspace(202.0, 358.0, 79)
    for y in (41.8, 43.0, 44.9):
        assert ground.sample(x, np.full(79, y)) == pytest.approx(10.0, abs=0.01)
    assert dem.sample(280.0, 43.0) == 11.3
    assert ground.use_fine and np.ndim(ground.sample(280.0, 43.0)) == 0
    np.testing.assert_array_equal(ground.sample(ROUTE[:, 0], ROUTE[:, 1]), dem.sample(ROUTE[:, 0], ROUTE[:, 1]))
    # A building on it stands on its top; one beside it on the ground.
    top = 10.0 + pf.ON_BED_M + pf.RAIL_RISE_M
    np.testing.assert_allclose(ground.floor(np.array([280.0, 280.0]), np.array([43.5, 60.0])), [top, 10.0], atol=0.01)


def test_the_terrain_gets_points_round_one():
    level = rail_ground.level(Dem(), doc(track()), ROUTE, HALF, 700.0)
    planned, _ = pf.plan([SIDE], doc(track()), level.sample, ROUTE, ROAD)
    corridor, none = shapely.box(-50, -100, 650, 100), np.empty((0, 2))
    pts = pf.Ground(level, planned, ROUTE, HALF).rail_edges(corridor, ROAD, none)
    ring = planned[0].shape.buffer(pf.FOOT_M, join_style="mitre").exterior
    on = shapely.distance(ring, shapely.points(pts)) < 0.02
    assert on.sum() > 50 and (~on).sum() > 50  # its own, and the track's
    assert not shapely.contains_xy(ROAD, *pts.T).any()


def test_its_meshes():
    planned, _ = plan(pf.Found(SIDE.shape, top=pf.ASPHALT))
    built = build(planned)
    top = BED + railways.RAIL_H + pf.RAIL_RISE_M
    assert {m.material for m in built.meshes} == {pf.CONCRETE, pf.ASPHALT, pf.STRIP, "walls"}
    assert set(built.materials) == set(built.textures) == {pf.CONCRETE, pf.ASPHALT, pf.STRIP}
    np.testing.assert_allclose(heights(built.meshes, pf.STRIP), top, atol=1e-3)
    assert heights(built.meshes, pf.CONCRETE).min() == pytest.approx(10.0 - pf.SINK_M)
    area = {}
    for m in built.meshes:
        m.validate()
        t = m.positions[m.triangles].astype(float)
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]) / 2
        assert ((n * m.normals[m.triangles[:, 0]]).sum(axis=1) >= 0).all()
        area[m.material] = area.get(m.material, 0) + n[:, 1].clip(0).sum()
    assert area[pf.STRIP] == pytest.approx(160 * pf.STRIP_M, rel=0.01)
    assert area[pf.CONCRETE] == pytest.approx(160 * pf.COPING_M, rel=0.01)  # its coping; the rest of it is upright
    assert area[pf.CONCRETE] + area[pf.STRIP] + area[pf.ASPHALT] == pytest.approx(planned[0].shape.area, rel=0.01)
    assert [m.name for m in built.meshes if not m.renderable] == ["1WALL_PLATFORM_000_0"]


def test_its_solid_near_the_road_only():
    far = pf.Found(shapely.translate(SIDE.shape, 0, 60) if hasattr(shapely, "translate") else shapely.box(200, 101, 360, 105))
    planned, _ = plan(far, tracks=[track(100.0)])
    assert all(m.renderable for m in build(planned).meshes)


def test_a_low_one_is_lifted_out_of_the_ground_a_road_is_graded_across():
    (p,), _ = plan(pf.Found(shapely.box(200, 41.3, 230, 44.5), pf.TRAM_RISE_M, True, pf.CONCRETE), tracks=[track(railway="tram")])
    slope = lambda e, n: 10.0 + 0.4 * ((np.asarray(e, float) > 215.0) & (np.asarray(n, float) > 41.0))  # noqa: E731
    built = pf.build([p], FRAME, flat(np.nan), slope, road_on(ROAD), ROUTE)
    m = next(m for m in built.meshes if m.material == pf.STRIP)
    high = m.positions[:, 1] - (10.0 + railways.FLUSH_M + pf.TRAM_RISE_M)
    assert m.positions[m.positions[:, 0] > 216.0][:, 1].min() >= 10.4 + pf.LEAST_UP_M - 0.02
    assert high.max() < 0.25 and high.min() == pytest.approx(0.0, abs=1e-3)


def test_a_shelter_stands_on_one_tagged_with_it_unless_a_building_does():
    planned, _ = plan(pf.Found(SIDE.shape, shelter=True))
    built = build(planned)
    shelter = np.concatenate([m.positions for m in built.meshes if m.material == pf.SHELTERS])
    top = BED + railways.RAIL_H + pf.RAIL_RISE_M
    assert built.stats["shelters"] == 1 and set(built.textures) == {pf.CONCRETE, pf.ASPHALT, pf.STRIP, pf.SHELTERS}
    assert shelter[:, 1].min() >= top - 1e-3 and shelter[:, 1].max() > top + 2.4
    north = -shelter[:, 2]
    assert north.min() > 40 + pf.EDGE_M + pf.COPING_M + pf.STRIP_M and north.max() < 45.0
    assert "shelters" not in build(planned, buildings=[shapely.box(270, 42, 280, 44)]).stats


def test_a_trams_is_low_and_none_needs_the_rails_drawn():
    (p,), _ = plan(pf.Found(shapely.box(200, 41.3, 230, 44.5), pf.TRAM_RISE_M, True, pf.CONCRETE), tracks=[track(railway="tram")])
    built = build([p], bed=np.nan)  # on a street its rails lie in the road
    assert built.stats["tram"] == 1
    np.testing.assert_allclose(heights(built.meshes, pf.STRIP), 10.0 + railways.FLUSH_M + pf.TRAM_RISE_M, atol=1e-3)


def test_what_osm_says_of_one(monkeypatch):
    area = shapely.box(0, 0, 100, 4)
    rows = [{"surface": "concrete", "train": "yes"}, {"tram": "yes", "shelter": "yes"}, {"light_rail": "yes", "train": "yes"},
            {"layer": "-3"}, {"level": "0;1"}, {"location": "underground"}, {"tunnel": "yes"}, {"disused": "yes"}, {"level": "-1"}]
    monkeypatch.setattr(osm.features, "query", lambda index, kind, bbox, epsg: [
        SimpleNamespace(tags={"railway": "platform", **t}, shape=area) for t in rows])
    got = osm.platforms(SimpleNamespace(osm_index="x"), (0, 0, 1, 1), 28355)
    assert [(p.tram, p.rise_m, p.top, p.shelter, p.level) for p in got] == [
        (False, 1.08, pf.CONCRETE, False, 0.0), (True, 0.29, pf.ASPHALT, True, 0.0), (False, 1.08, pf.ASPHALT, False, 0.0),
        (False, 1.08, pf.ASPHALT, False, -1.0)]


def test_every_region_has_them_and_new_zealands_are_lower(monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(osm, "platforms", lambda settings, bbox, epsg, **kw: asked.append((epsg, kw)) or [])
    for region in (TASMANIA, australia(56), NEW_ZEALAND):
        assert region.platforms((0, 0, 1, 1), SimpleNamespace(osm_index="x")) == []
        assert region.platforms((0, 0, 1, 1), SimpleNamespace(osm_index=None)) == []
    assert asked == [(TASMANIA.epsg, {}), (28356, {}), (NEW_ZEALAND.epsg, {"rail_rise_m": 0.68})]


def test_a_routes_high_bridge_has_one_under_it():
    n = len(ROUTE)
    s = ROUTE[:, 0]
    c = {"s": s, "xy": ROUTE, "heading": np.zeros(n), "z": np.where((s > 100) & (s < 200), 16.0, 12.0),
         "bridge": ((s > 100) & (s < 200)) | ((s > 300) & (s < 400))}
    road = mesh_stage._low_road(c, {"half_left": HALF, "half_right": HALF}, flat(10.0))
    assert not road.contains(shapely.Point(150, 0))
    assert road.contains(shapely.Point(350, 0)) and road.contains(shapely.Point(50, 0))
