"""Water beside the road: polygons from a classification, a level from the elevation, flat surfaces."""

import numpy as np
import pytest
import shapely

from mapcreator.core import package, water
from mapcreator.core.scene import LocalFrame

E0, N0 = 500000.0, 5250000.0
LAKE = shapely.Point(E0 + 200, N0 + 150).buffer(80)  # a round lake beside a road along y = N0


def region():
    road = shapely.LineString([(E0 - 400, N0), (E0 + 800, N0)])
    return road.buffer(300).difference(road.buffer(8))


def is_lake(x, y):
    return shapely.contains_xy(LAKE, x, y)


def dem(x, y):
    """Land at 12 m, the lake bed at 5 m with a noisy surface reading around it."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    inside = shapely.contains_xy(LAKE, x, y)
    rng = np.random.default_rng(0)
    return np.where(inside, 5.0 + rng.normal(0, 0.2, x.shape), 12.0)


def test_a_lake_becomes_one_body_at_its_water_level():
    bodies = water.bodies(is_lake, region(), dem)
    assert len(bodies) == 1
    b = bodies[0]
    assert b.polygon.area == pytest.approx(LAKE.area, rel=0.15)  # traced on a 10 m grid, then smoothed
    assert 4.6 < b.level < 5.2
    assert b.kind == "LAKE"


def test_the_ground_inside_sits_below_the_surface_and_the_shore_is_untouched():
    bodies = water.bodies(is_lake, region(), dem)
    ground = water.lowered(dem, bodies)
    centre = ground(np.array([E0 + 200]), np.array([N0 + 150]))
    assert centre[0] <= bodies[0].level - water.DEPTH_M + 1e-9
    far = ground(np.array([E0 - 300]), np.array([N0 + 200]))
    assert far[0] == 12.0


def test_surfaces_are_flat_at_the_level_face_up_and_cover_the_lake():
    bodies = water.bodies(is_lake, region(), dem)
    frame = LocalFrame(E0, N0, 0.0)
    meshes = water.meshes(bodies, frame)
    assert meshes and all(m.name.startswith("WATER_") and m.material == "water" for m in meshes)
    for m in meshes:
        m.validate()
        p = m.positions.astype(float)
        assert np.allclose(p[:, 1], bodies[0].level, atol=1e-3)
        t = m.triangles
        up = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])[:, 1]
        assert (up > 0).all()
    area = 0.0
    for m in meshes:
        a, b, c = (m.positions[m.triangles[:, k]].astype(float)[:, [0, 2]] for k in range(3))
        area += float(0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])).sum())
    assert area == pytest.approx(bodies[0].polygon.area, rel=1e-3)


def test_specks_are_dropped_and_a_dry_corridor_has_no_water():
    speck = shapely.Point(E0 + 100, N0 + 100).buffer(9)
    assert water.bodies(lambda x, y: shapely.contains_xy(speck, x, y), region(), dem) == []
    assert water.bodies(lambda x, y: np.zeros(np.shape(x), bool), region(), dem) == []


def test_the_level_comes_from_the_shore_not_the_bathymetry():
    # A bay whose DEM carries depths: 0.2 m along the shore, 10 m down in the middle, and the corridor's
    # edge cutting across the deep water.
    bay = shapely.box(E0 - 200, N0 + 60, E0 + 600, N0 + 400)

    def deep(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        d = shapely.distance(bay.exterior, shapely.points(x, y))
        return np.where(shapely.contains_xy(bay, x, y), np.where(d < 12, 0.2, -10.0), 4.0)

    bodies = water.bodies(lambda x, y: shapely.contains_xy(bay, x, y), region(), deep)
    assert len(bodies) == 1 and bodies[0].level == pytest.approx(0.2, abs=0.05)


def paddock(x, y):
    """Ground falling 1 in 80 to the south, with LAKE dug 0.8 m into the low side of it and its water at 4 m."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    return np.where(shapely.contains_xy(LAKE, x, y), 4.0, np.maximum(4.2 + (y - N0 - 70) / 80.0, 4.2))


def over_the_ground(b, ground, off=2.0):
    """How much of the ground `off` metres outside a body its water stands over."""
    ring = shapely.get_coordinates(shapely.segmentize(b.polygon.buffer(off).boundary, 2.0))
    return np.mean(ground(ring[:, 0], ring[:, 1]) < b.level - 0.05)


@pytest.mark.parametrize("east, north", [(0, 0), (6, 0), (0, 6), (0, -6), (-5, 5)])
def test_a_lake_mapped_a_few_metres_off_does_not_stand_over_the_grass(east, north):
    moved = shapely.affinity.translate(LAKE, east, north)
    (b,) = water.mapped([water.Mapped(moved, flowing=False)], *corridor_and_road(), paddock)
    assert over_the_ground(b, paddock) <= water.LAKE_BANK_SHARE
    assert 3.8 < b.level < 4.3  # and it isn't far under its banks either


def test_satellite_water_does_not_stand_over_the_grass():
    moved = shapely.affinity.translate(LAKE, 5, 5)
    (b,) = water.bodies(lambda x, y: shapely.contains_xy(moved, x, y), region(), paddock)
    assert over_the_ground(b, paddock) <= water.LAKE_BANK_SHARE and 3.8 < b.level < 4.3


def test_a_lake_by_a_creek_keeps_its_level_where_the_creek_is_low():
    # A creek 1.5 m lower runs out of it, and a river mapped beside it isn't its bank.
    def drained(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        return np.where((np.abs(x - E0 - 200) < 4) & (y < N0 + 71), 2.5, paddock(x, y))

    (b,) = water.mapped([water.Mapped(LAKE, flowing=False)], *corridor_and_road(), drained)
    assert b.level == pytest.approx(4.0, abs=0.05)


def test_the_sea_is_not_pulled_down_by_the_depths_outside_its_outline():
    bay = shapely.box(E0 - 200, N0 + 60, E0 + 600, N0 + 200)

    def deep(x, y):  # the water goes on past the satellite's outline, and deeper
        return np.where(np.asarray(y, float) > N0 + 210, -10.0, np.where(np.asarray(y, float) > N0 + 60, 0.2, 3.0))

    (b,) = water.bodies(lambda x, y: shapely.contains_xy(bay, x, y), region(), deep)
    assert b.level == pytest.approx(0.2, abs=0.05)


def test_large_water_near_sea_level_is_the_sea():
    bay = shapely.box(E0 - 400, N0 + 40, E0 + 800, N0 + 300)
    bodies = water.bodies(lambda x, y: shapely.contains_xy(bay, x, y), region(), lambda x, y: np.full(np.shape(x), 0.3))
    assert len(bodies) == 1 and bodies[0].kind == "SEA"
    assert water.summary(bodies)["type"] == "SEA"


def test_csp_water_shader_is_configured_only_when_there_is_water():
    with_water = package.ext_config_ini(grass_materials=["grass"], road_materials=["road"], version="t",
                                        water_materials=["water"], water_type="SEA")
    assert "[INCLUDE: common/materials_track.ini]" in with_water
    assert "[Material_Water]" in with_water and "Materials=water" in with_water and "Type=SEA" in with_water
    dry = package.ext_config_ini(grass_materials=["grass"], road_materials=["road"], version="t")
    assert "Material_Water" not in dry and "INCLUDE" not in dry


# ----- mapped water -----

RIVER = shapely.LineString([(E0 - 600, N0 + 60), (E0 - 100, N0 + 40), (E0 + 300, N0 + 90), (E0 + 900, N0 + 60)]).buffer(5)


def valley(x, y):
    """Ground falling 1 in 100 to the east, with a river 10 m wide set 1.5 m into it, read with 0.2 m of noise, and a
    false dam 1 m high where a log lies across."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    fall = 30.0 - (x - E0) / 100.0
    rng = np.random.default_rng(1)
    bed = fall - 1.5 + rng.normal(0, 0.1, x.shape) + np.where(np.abs(x - E0 - 100) < 3, 1.0, 0.0)
    return np.where(shapely.distance(RIVER, shapely.points(x, y)) < 0.5, bed, fall)


def corridor_and_road():
    road = shapely.LineString([(E0 - 400, N0), (E0 + 800, N0)])
    return road.buffer(300), road.buffer(8)


def river():
    return water.mapped([water.Mapped(RIVER, flowing=True)], *corridor_and_road(), valley)


def test_a_narrow_river_falls_along_its_length_and_never_rises():
    (b,) = river()
    assert b.surface is not None and b.polygon.area == pytest.approx(
        RIVER.intersection(corridor_and_road()[0]).area, rel=0.05)
    x = np.arange(E0 - 390, E0 + 790, 5.0)
    line = shapely.LineString([(E0 - 600, N0 + 60), (E0 - 100, N0 + 40), (E0 + 300, N0 + 90), (E0 + 900, N0 + 60)])
    y = np.interp(x, *np.array(line.coords).T)
    z = b.level_at(x, y)
    assert np.diff(z).max() < 0.01  # not even at the false dam
    assert np.abs(z - (28.5 - (x - E0) / 100.0)).max() < 0.5


def test_the_river_lies_between_its_banks():
    bodies = river()
    (b,), (corridor, road) = bodies, corridor_and_road()
    ground = water.lowered(valley, bodies)
    pts = water.banks(bodies, corridor, road)
    inside = shapely.contains_xy(b.polygon, pts[:, 0], pts[:, 1])
    assert inside.any() and (~inside).any()
    above = ground(pts[:, 0], pts[:, 1]) - b.level_at(pts[:, 0], pts[:, 1])
    assert (above[inside] <= -water.DEPTH_M + 1e-6).all() and (above[~inside] >= water.BANK_LIP_M - 1e-6).all()
    assert not shapely.contains_xy(road, pts[:, 0], pts[:, 1]).any()
    (m,) = water.meshes(bodies, LocalFrame(E0, N0, 0.0))
    m.validate()
    assert np.ptp(m.positions[:, 1]) > 8.0


def test_a_river_under_the_road_is_level_either_side_and_off_the_road():
    across = shapely.LineString([(E0, N0 - 300), (E0, N0 + 300)]).buffer(6)
    corridor, road = corridor_and_road()
    bodies = water.mapped([water.Mapped(across, flowing=True)], corridor, road,
                          lambda x, y: 10.0 - np.abs(np.asarray(y, float) - N0 - 300) / 200)
    assert len(bodies) == 2
    assert all(b.polygon.distance(shapely.LineString([(E0 - 400, N0), (E0 + 800, N0)])) > 6 for b in bodies)
    a, b = (float(w.level_at(np.array([E0]), np.array([y]))[0])
            for w, y in zip(sorted(bodies, key=lambda w: w.polygon.centroid.y), (N0 - 9, N0 + 9)))
    assert a == pytest.approx(b, abs=0.2)


def test_a_lake_is_level_and_one_the_ground_contradicts_is_left_out():
    pond = [water.Mapped(LAKE, flowing=False)]
    (b,) = water.mapped(pond, *corridor_and_road(), dem)
    assert b.surface is None and 4.6 < b.level < 5.2
    # An outline half off a hillside: the DEM knows of no wall that could hold it.
    assert water.mapped(pond, *corridor_and_road(), lambda x, y: (np.asarray(y, float) - N0) / 3) == []


def test_a_river_mapped_as_a_line_is_drawn_only_in_a_channel():
    line = shapely.LineString([(E0 - 300, N0 + 60), (E0 + 300, N0 + 60)])
    shapes = [water.Mapped(line, flowing=True, width_m=4.0)]

    def gully(x, y):
        return np.where(np.abs(np.asarray(y, float) - N0 - 60) < 4, 9.0, 11.0)

    (b,) = water.mapped(shapes, *corridor_and_road(), gully)
    assert b.estimated and water.summary([b])["estimated_width"] == 1
    assert water.mapped(shapes, *corridor_and_road(), lambda x, y: np.asarray(y, float) - N0) == []  # a hillside


def test_a_line_that_may_lie_off_its_river_is_moved_into_the_channel():
    middle = shapely.LineString([(E0 - 600, N0 + 60), (E0 - 100, N0 + 40), (E0 + 300, N0 + 90), (E0 + 900, N0 + 60)])
    beside = shapely.affinity.translate(middle, 0, 12)

    def drawn(off):
        got = water.mapped([water.Mapped(beside, True, 6.0, off)], *corridor_and_road(), valley)
        return shapely.union_all([b.polygon for b in got]) if got else shapely.Polygon()

    assert drawn(0.0).area == 0
    assert drawn(20.0).intersection(RIVER).area > 0.9 * drawn(20.0).area > 0.7 * 6 * 1100


def test_a_coarse_dem_shows_no_channel_so_a_line_is_drawn_but_not_down_a_steep_hill():
    line = shapely.LineString([(E0 - 390, N0 + 60), (E0 + 790, N0 + 60)])
    mapped = [water.Mapped(line, True, 6.0, 20.0)]

    def drawn(fall):
        got = water.mapped(mapped, *corridor_and_road(), lambda x, y: 90.0 - fall * (np.asarray(x) - E0), True)
        assert all(b.estimated for b in got)
        return sum(b.polygon.area for b in got)

    assert drawn(0.02) == pytest.approx(6 * 1180, rel=0.05) and drawn(0.1) == 0


def test_a_creek_keeps_its_own_level_above_the_river_it_joins():
    def dem(x, y):  # level at the river, and rising 1 in 40 to the north of it
        return 20.0 + np.clip(np.asarray(y, float) - N0 - 100, 0, None) / 40

    river = shapely.LineString([(E0 - 390, N0 + 100), (E0 + 790, N0 + 100)])
    creek = shapely.LineString([(E0 + 200, N0 + 100), (E0 + 200, N0 + 295)])
    both = [water.Mapped(river, True, 8.0, 20.0), water.Mapped(creek, True, 3.0, 20.0)]
    (b,) = water.mapped(both, *corridor_and_road(), dem, True)
    assert b.level_at([E0 + 200.0], [N0 + 280.0])[0] == pytest.approx(24.3, abs=0.5)
    assert b.level_at([E0 + 390.0], [N0 + 100.0])[0] == pytest.approx(19.9, abs=0.2)  # as far down, but on the river


@pytest.mark.parametrize("coarse", [True, False])
def test_a_river_with_creeks_still_runs_out_at_its_own_lower_end(coarse):
    line = [(E0 - 390, N0 + 60), (E0 + 790, N0 + 60)]
    creeks = [[(E0 - 300, N0 + 60), (E0 - 300, N0 + 200), (E0 - 390, N0 + 290)],  # each longer than the river's own end
              [(E0 + 700, N0 + 60), (E0 + 700, N0 + 200), (E0 + 600, N0 + 290)]]

    def dem(x, y):  # falling east, the creeks' valleys falling to the river
        x, y = np.asarray(x, float), np.asarray(y, float)
        z = 30.0 - (x - E0) / 100 + np.clip(y - N0 - 66, 0, None) / 30
        wet = shapely.union_all([shapely.LineString(p) for p in (line, *creeks)]).buffer(6)
        return z - 1.5 * shapely.contains_xy(wet, x, y)

    shapes = [water.Mapped(shapely.LineString(p), True, 4.0, 20.0) for p in (line, *creeks)]
    b = max(water.mapped(shapes, *corridor_and_road(), dem, coarse), key=lambda b: b.polygon.area)
    x = np.arange(E0 - 380, E0 + 780, 10.0)
    assert np.diff(b.level_at(x, np.full(len(x), N0 + 60.0))).max() < 0.02
    for tip in ((E0 + 625.0, N0 + 267.5), (E0 - 367.0, N0 + 267.0)):  # and a creek isn't taken for its way out
        assert b.level_at([tip[0]], [tip[1]])[0] == pytest.approx(float(dem(*tip)), abs=1.0)


def test_a_river_comes_down_to_the_ground_carved_under_a_bridge_over_some_way():
    def dem(x, y):  # level, but for a hollow 6 m deep
        return 20.0 - 6.0 * (np.abs(np.asarray(x, float) - E0) < 20)

    line = shapely.LineString([(E0 - 390, N0 + 100), (E0 + 790, N0 + 100)])
    (b,) = water.mapped([water.Mapped(line, True, 8.0, 20.0)], *corridor_and_road(), dem, True)
    x = np.arange(E0 - 380, E0 + 780, 10.0)
    z = b.level_at(x, np.full(len(x), N0 + 100.0))
    assert z.min() < 14.1 and max(z[0], z[-1]) > 19.5
    assert np.abs(np.diff(z)).max() < 0.02 * 10 * 1.3  # one side falls to it, the other runs on level from it


def test_a_line_that_may_lie_off_its_river_keeps_off_the_road():
    corridor, road = corridor_and_road()
    line = shapely.LineString([(E0 - 390, N0 + 10), (E0 + 790, N0 + 10)])
    (b,) = water.mapped([water.Mapped(line, True, 8.0, 20.0)], corridor, road, lambda x, y: 0 * np.asarray(x), True)
    assert b.polygon.distance(road) == pytest.approx(water.LINE_CLEAR_M, abs=0.05)


def test_satellite_water_adds_to_the_map_but_not_strips_beside_it():
    known = water.mapped([water.Mapped(LAKE, flowing=False)], *corridor_and_road(), dem)
    bigger = LAKE.buffer(9)
    other = shapely.Point(E0 + 600, N0 + 150).buffer(60)
    found = water.bodies(lambda x, y: shapely.contains_xy(shapely.union(bigger, other), x, y), region(), dem, known)
    assert len(found) == 1 and found[0].polygon.intersects(other) and not found[0].mapped


def test_trees_stand_on_the_bank_not_in_the_river():
    out = water.outline([water.Mapped(RIVER, flowing=True), water.Mapped(LAKE, flowing=False)], RIVER.buffer(500), valley)
    road = np.column_stack([np.arange(E0 - 400, E0 + 800, 1.0), np.full(1200, N0)])
    xy = np.array([(E0 - 100, N0 + 42.0), (E0 + 200, N0 + 150.0), (E0, N0 + 200.0)])
    at, keep = water.onto_banks(out, xy, road)
    assert keep.tolist() == [True, False, True]  # over the river, out on the lake, on land
    assert not water.covered(out, at[keep]).any()
    assert np.hypot(*(at[0] - xy[0])) < 6 and (at[2] == xy[2]).all()


def test_the_list_s_dry_and_built_water_is_left_out(monkeypatch):
    from mapcreator.providers.tas_list import waterways as tas

    ring = [[0, 0], [0, 100], [100, 100], [100, 0], [0, 0]]

    def area(kind, sub, perennial):
        return {"attributes": {"HYDARTY1": kind, "HYDARTY2": sub, "PERENNIAL": perennial}, "geometry": {"rings": [ring]}}

    def fetch(layer, bbox, fields, where, settings):
        if layer == tas.LINES:
            return [{"attributes": {"HYD_CLASS": "Minor River"}, "geometry": {"paths": [[[0, 0], [50, 0]]]}},
                    {"attributes": {"HYD_CLASS": "Tributary"}, "geometry": {"paths": [[[0, 0], [50, 0]]]}}]
        return [area("Watercourse", "Watercourse", "Perennial"), area("Watercourse", "Watercourse", "Intermittent"),
                area("Water Body", "Natural or dammed freshwa", "Perennial"), area("Water Body", "Swimming pool", "Perennial"),
                area("Artificial Watercourse", "Spillway", "Perennial"), area("Estuary", "Stream", "N/A")]

    monkeypatch.setattr(tas, "_fetch", fetch)
    got = tas.waterways((0, 0, 1, 1), None)
    assert [(m.flowing, m.width_m) for m in got] == [(True, None), (False, None), (False, None), (True, 3.0)]


def test_on_a_coarse_dem_a_river_keeps_under_the_low_ground_beside_it():
    def bumpy(x, y):  # a river falling east, with a stand of trees the DEM reads as ground on one stretch of it
        x = np.asarray(x, float)
        return 20.0 - (x - E0) / 500 + 6.0 * np.exp(-(((x - E0 - 150) / 60) ** 2))

    def over_the_banks(coarse):
        got = water.mapped([water.Mapped(RIVER, flowing=True)], *corridor_and_road(), bumpy, coarse)
        assert got
        out = [shapely.get_coordinates(shapely.segmentize(b.polygon.buffer(1).boundary, 5)) for b in got]
        return max(float(np.max(b.level_at(*p.T) - bumpy(*p.T))) for b, p in zip(got, out))

    assert over_the_banks(True) < 0.3 < 1.0 < over_the_banks(False)


def test_on_a_coarse_dem_a_river_is_level_from_bank_to_bank():
    def tilted(x, y):  # its north bank read up to 4 m too high, as a coarse DEM does below a steep hill
        return 20.0 - (np.asarray(x, float) - E0) / 500 + np.clip(np.asarray(y, float) - N0 - 30, 0, 40) / 10

    wide = shapely.box(E0 - 600, N0 + 30, E0 + 900, N0 + 70)
    (b,) = water.mapped([water.Mapped(wide, flowing=True)], *corridor_and_road(), tilted, True)
    x = np.arange(E0 - 250, E0 + 650, 20.0)
    south, north = (b.level_at(x, np.full(len(x), N0 + y)) for y in (31.0, 69.0))
    assert np.abs(north - south).max() < 0.25
    assert (north < tilted(x, np.full(len(x), N0 + 30.0)) + 0.3).all()  # by the low bank


def test_mapped_water_is_drawn_on_into_its_bank_but_not_onto_other_water_or_far_under_a_road():
    corridor, road = corridor_and_road()
    lake = water.WaterBody(LAKE, 5.0, mapped=True)
    pond = water.WaterBody(shapely.Point(E0 + 300, N0 + 150).buffer(19.5), 5.2, mapped=True)  # half a metre away
    under = shapely.box(E0 + 100, N0 + 60, E0 + 300, N0 + 75)

    def drawn(**kw):
        frame, out = LocalFrame(E0, N0, 0.0), []
        for m in water.meshes([lake, pond], frame, **kw):
            p = m.positions.astype(float)
            out.append(shapely.union_all(shapely.polygons(
                np.stack([p[m.triangles][..., 0] + E0, N0 - p[m.triangles][..., 2]], axis=-1)), grid_size=0.001))
        return out

    a, b = drawn()
    assert a.contains(LAKE.buffer(-0.1)) and a.area > LAKE.buffer(0.7).area
    assert a.intersection(pond.polygon).area < 0.1 and b.intersection(LAKE).area < 0.1
    clipped = drawn(footprint=under)[0]
    assert clipped.intersection(under.buffer(-water.BANK_UNDER_M)).area < 0.1


def test_a_bar_the_satellite_saw_under_water_is_no_pond_inside_the_river():
    river = shapely.box(E0 - 200, N0 + 100, E0 + 400, N0 + 250)
    bar = shapely.box(E0 + 50, N0 + 150, E0 + 130, N0 + 190)
    known = [water.WaterBody(river.difference(bar), 5.0, mapped=True)]

    def is_water(x, y):
        return shapely.contains_xy(river, x, y)

    assert water.bodies(is_water, region(), dem, known) == []


def test_the_shoreline_s_points_are_close_enough_that_no_triangle_spans_the_bank():
    corridor, road = corridor_and_road()
    pts = water.banks([water.WaterBody(LAKE, 5.0, mapped=True)], corridor, road)
    ring = pts[~shapely.contains_xy(LAKE, pts[:, 0], pts[:, 1])]
    a = np.sort(np.arctan2(ring[:, 1] - N0 - 150, ring[:, 0] - E0 - 200))
    assert np.max(np.diff(a)) * 81 < 2 * (water.BANK_IN_M + water.BANK_OUT_M) + 1.0


def test_water_goes_on_to_a_road_s_bank_that_is_near():
    bank = shapely.box(E0 + 100, N0 + 40, E0 + 300, N0 + 67)  # its foot is 3 m from the lake's edge
    lake = [water.WaterBody(LAKE, 5.0, mapped=True)]

    def reaches(footprint):
        return min(float(-m.positions[:, 2].max()) for m in water.meshes(lake, LocalFrame(E0, N0, 0.0), footprint=footprint))

    assert reaches(None) > 69.0  # the lake's edge, less EDGE_M
    assert 65.4 < reaches(bank) < 66.6  # in under the bank, and no further


@pytest.mark.parametrize("share", [0.0, water.LEVEL_SHARE, water.BANK_SHARE, 0.5, 1.0])
def test_the_low_side_of_many_places_at_once_is_numpy_s_quantile_to_the_last_bit(share):
    rng = np.random.default_rng(4)
    of = rng.integers(0, 60, 400)
    of = of[of != 7]  # a place with no heights near it
    h = np.round(rng.normal(120.0, 9.0, len(of)), rng.integers(1, 9))
    found = water._quantiles(of, h, 61, share)
    want = [np.quantile(h[of == k], share) if (of == k).any() else np.nan for k in range(61)]
    assert np.array_equal(found, want, equal_nan=True) and np.isnan(found[[7, 60]]).all()


ARM = shapely.box(E0 - 200, N0 + 40, E0 + 400, N0 + 70)  # a reservoir's arm, 32 m from the road's own ground
ROAD = shapely.LineString([(E0 - 400, N0), (E0 + 800, N0)]).buffer(8, cap_style="flat")


def hillside(x, y):
    """What a 30 m DEM has beside that arm, whose water is at 5 m: nothing of the valley it lies in."""
    return np.full(np.broadcast(x, y).shape, 20.0)


def down_to_the_arm(dem=hillside, bodies=None, **kw):
    return water.sloped(dem, bodies or [water.WaterBody(ARM, 5.0)], region(), ROAD, **kw)


def test_on_a_coarse_dem_the_land_slopes_down_to_the_water():
    y = N0 + 70 + np.arange(0.5, 60.0, 0.5)
    h = down_to_the_arm()(np.full_like(y, E0 + 100), y)
    assert h[0] < 5.0 + water.SLOPE_BANK_M + 0.5  # it was 15 m up at the shore
    assert (np.diff(h) >= 0).all() and np.diff(h).max() <= 0.5 / water.SLOPE_PER_M + 0.01
    assert h[-1] == 20.0 and h.min() >= 5.0


def test_the_road_and_the_houses_keep_their_ground_beside_water_on_a_coarse_dem():
    house = shapely.box(E0 + 100, N0 + 80, E0 + 110, N0 + 90)
    ground = down_to_the_arm(stays=[house, None])
    x, y = np.meshgrid(np.arange(E0 - 150, E0 + 350, 7.0), np.arange(N0 - 8, N0 + 8.1, 2.0))
    assert (ground(x, y) == 20.0).all()
    assert (ground(*np.array(house.buffer(0.5).exterior.coords).T) == 20.0).all()
    # Between the road and the water it falls all the way, with no step at either.
    y = np.arange(N0 + 8, N0 + 40, 0.5)
    h = ground(np.full_like(y, E0 + 100), y)
    assert h[0] == 20.0 and h[-1] < 7.0 and np.abs(np.diff(h)).max() < 0.5


def test_a_dem_that_shows_the_shore_is_left_as_it_is():
    x, y = np.meshgrid(np.arange(E0 - 250, E0 + 450, 9.0), np.arange(N0 - 50, N0 + 150, 9.0))
    fine = down_to_the_arm(coarse=lambda x, y: np.zeros(np.shape(x), bool))
    assert (fine(x, y) == hillside(x, y)).all()
    # Where only the west is coarse, only the west's shore comes down.
    mixed = down_to_the_arm(coarse=lambda x, y: np.asarray(x) < E0)
    at = np.array([E0 - 100, E0 + 200])
    assert mixed(at, np.full(2, N0 + 71)).tolist() == pytest.approx([5.0 + water.SLOPE_BANK_M, 20.0], abs=0.5)


def test_land_lower_than_the_water_s_bank_is_not_raised():
    def low(x, y):
        return np.where(np.asarray(x) < E0, 20.0, 5.2)

    x, y = np.meshgrid(np.arange(E0 - 190, E0 + 390, 6.0), np.arange(N0 + 71, N0 + 140, 6.0))
    h, was = down_to_the_arm(low)(x, y), low(x, y)
    assert (h <= was).all() and (h[was < 6] == 5.2).all()


def test_a_bar_between_two_waters_on_a_coarse_dem_stays_above_both():
    lagoon = shapely.box(E0 - 200, N0 + 80, E0 + 400, N0 + 150)  # 10 m past the arm
    ground = down_to_the_arm(bodies=[water.WaterBody(ARM, 5.0), water.WaterBody(lagoon, 5.4)])
    h = ground(np.full(5, E0 + 100), N0 + np.linspace(70.5, 79.5, 5))
    assert h.min() > 5.4 + 0.2 and h[2] > 5.4 + 1.0


def test_dry_land_and_a_shore_that_s_right_change_nothing():
    assert water.sloped(hillside, [], region(), ROAD) is hillside
    assert down_to_the_arm(bank := lambda x, y: np.full(np.shape(x), 5.3)) is bank


def test_only_coarse_heights_have_their_shores_sloped(monkeypatch):
    from types import SimpleNamespace

    from mapcreator.pipeline import mesh_stage

    monkeypatch.setattr(mesh_stage.route_stage, "rail_lines", lambda work: [])
    house, c = shapely.box(E0, N0, E0 + 10, N0 + 10), {"xy": np.array([[E0, N0], [E0 + 100, N0]])}
    place = SimpleNamespace(buildings=lambda box, settings: [house])

    def down(xy):
        raise OSError("the index is down")

    fine = SimpleNamespace(resolution_m=5.0)
    coarse = SimpleNamespace(resolution_m=30.0)
    mixed = SimpleNamespace(resolution_m=2.0, lidar_mask=lambda xy: np.asarray(xy)[:, 0] > E0 + 50)
    unknown = SimpleNamespace(resolution_m=2.0, lidar_mask=down)
    assert mesh_stage._stays(place, None, None, c, fine) is None
    assert mesh_stage._stays(place, None, None, c, unknown) is None
    for dem in (coarse, mixed):
        assert house in mesh_stage._stays(place, None, None, c, dem)
    assert mesh_stage._coarse_at(coarse) is None  # everywhere
    assert mesh_stage._coarse_at(mixed)(np.array([E0, E0 + 90]), np.array([N0, N0])).tolist() == [True, False]


def test_a_sports_ground_the_satellite_takes_for_water_stays_dry():
    from types import SimpleNamespace

    from mapcreator.pipeline import mesh_stage

    def seen(x, y):  # artificial grass at 0 to 100 m, and a lake from 300 m
        return ((x > 0) & (x < 100) | (x > 300) & (x < 420)) & (np.abs(y) < 40)

    region = shapely.box(-50, -100, 500, 100)
    yards = SimpleNamespace(courts=[shapely.box(3, -38, 97, 38)], ovals=[])
    level = lambda x, y: np.full(np.shape(x), 5.0)  # noqa: E731
    dry = water.bodies(mesh_stage._not_pitches(seen, yards), region, level)
    assert len(water.bodies(seen, region, level)) == 2
    assert len(dry) == 1 and dry[0].polygon.bounds[0] > 280
    assert mesh_stage._not_pitches(seen, None) is seen
