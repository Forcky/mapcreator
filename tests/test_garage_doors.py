"""Garage doors where a driveway ends at a wall (`core.garage_doors`), and the wall round one (`core.buildings`)."""

import numpy as np
import pytest
import shapely

from mapcreator.core import buildings, facades, garage_doors, house_drives, streets
from mapcreator.core.garage_doors import DOUBLE_M, SINGLE_M, End, fit, made_up, mapped
from mapcreator.core.scene import LocalFrame


def _house(e=0.0, n=20.0, wide=16.0, deep=10.0):
    return shapely.box(e, n, e + wide, n + deep, ccw=True)


def _way(*xy, kind=streets.DRIVEWAY):
    return streets.Street(shapely.LineString(xy), 3.0, kind)


def _door(ends, *houses):
    doors = [d for of in fit(ends, list(houses)).values() for d in of.values()]
    return doors[0] if len(doors) == 1 else None


def test_a_mapped_driveway_that_stops_short_of_a_wall_gets_a_door_there():
    street, drive = _way((-50, 0), (50, 0), kind=streets.ROAD), _way((4, 0), (4, 18))
    ends = mapped([street, drive])
    assert [e.at for e in ends] == [(4.0, 18.0)]  # its other end is on the street
    doors = fit(ends, [_house()])
    (corner, door), = doors[0].items()
    assert corner == (0.0, 20.0)  # the wall along the street, from its first corner
    assert (door.a + door.b) / 2 == pytest.approx(4.0) and door.b - door.a == pytest.approx(DOUBLE_M)


def test_a_driveway_drawn_on_into_the_garage_has_its_door_where_it_went_through_the_wall():
    door = _door(mapped([_way((4, 0), (4, 22))]), _house())
    assert door is not None and (door.a + door.b) / 2 == pytest.approx(4.0)


@pytest.mark.parametrize("drive", [
    _way((4, 0), (4, 12)),  # too far short of it
    _way((-6, 0), (-6, 30)),  # past the house
    _way((-14, 9), (2, 19)),  # along the wall more than at it
])
def test_no_door_where_the_driveway_doesn_t_end_at_the_wall(drive):
    assert not fit(mapped([drive]), [_house()])


def test_a_driveway_that_goes_on_as_another_way_has_no_end_there():
    assert len(mapped([_way((4, 0), (4, 18)), _way((4, 18), (4, 40), kind=streets.PATH)])) == 1


@pytest.mark.parametrize("wide, door_m", [(16.0, DOUBLE_M), (10.0, SINGLE_M), (6.0, DOUBLE_M), (4.0, SINGLE_M)])
def test_a_double_door_goes_on_a_garage_s_own_front_or_a_wide_house(wide, door_m):
    door = _door([End((wide / 2, 19.0), (0.0, 1.0))], _house(wide=wide))
    assert door.b - door.a == pytest.approx(door_m)


def test_a_door_moves_along_a_little_to_fit_and_no_further():
    near = _door([End((1.0, 19.0), (0.0, 1.0), double=False)], _house())
    assert near.a == pytest.approx(garage_doors.JAMB_M)
    assert _door([End((0.05, 19.0), (0.0, 1.0), double=False)], _house()).a == pytest.approx(garage_doors.JAMB_M)
    assert not fit([End((1.0, 19.0), (0.0, 1.0))], [_house(wide=2.5)])  # no room for one


def test_the_made_up_driveways_doors_are_as_wide_as_they_are():
    def drive(half, beside=False):
        ring = [(2.4, 5), (5.6, 5), (5.6, 12), (4 + half, 20.2), (4 - half, 20.2), (2.4, 12)]
        return house_drives.Drive("L", 2.2, 5.8, shapely.Polygon(ring), beside)

    ends = made_up([drive(2.5), drive(1.6), drive(1.6, beside=True)])
    assert [e.double for e in ends] == [True, False]
    assert _door(ends[1:], _house()).b - _door(ends[1:], _house()).a == pytest.approx(SINGLE_M)


def _build(doors, ground=lambda e, n: np.zeros(len(e)), kind="house"):
    b, summary = buildings.Building(_house(), kind=kind, levels=1), {}
    meshes = buildings.building_meshes([b], ground, LocalFrame(0.0, 0.0, 0.0), np.random.default_rng(3), summary=summary,
                                       doors=doors)
    return meshes, summary["garage_doors"]


def _front(meshes):
    """The front wall's triangles, as (material, the area) and all their corners (along, up)."""
    out = []
    for m in meshes:
        if m.name.startswith("BUILDING_WALL"):
            tri = m.positions[m.triangles]
            on = np.abs(tri[:, :, 2] + 20.0).max(axis=1) < 0.01
            out += [(m.material, shapely.Polygon(t[:, :2])) for t in tri[on]]
    return out


def test_the_wall_is_whole_round_a_door_and_other_walls_stay_as_they_were():
    doors = fit([End((4.0, 19.0), (0.0, 1.0))], [_house()])
    (plain, none), (built, one) = _build(None), _build(doors)
    assert (none, one) == (0, 1)
    before, after = _front(plain), _front(built)
    assert sum(p.area for _, p in after) == pytest.approx(sum(p.area for _, p in before), abs=0.01)
    assert shapely.union_all([p for _, p in after]).area == pytest.approx(sum(p.area for _, p in after), abs=0.01)
    door = shapely.union_all([p for m, p in after if m == "wall_garage_door"])
    assert door.bounds == pytest.approx((1.6, 0.0, 6.4, garage_doors.HEIGHT_M), abs=0.02)
    assert "wall_garage_door" in buildings.materials_used(built)
    collider = [next(m for m in x if m.name == "1WALL_BUILDINGS") for x in (plain, built)]
    np.testing.assert_array_equal(collider[0].positions, collider[1].positions)


def test_a_door_stands_on_the_ground_outside_it_below_the_floor_of_a_house_on_a_slope():
    doors = fit([End((4.0, 19.0), (0.0, 1.0))], [_house()])
    built, one = _build(doors, lambda e, n: (np.asarray(e) - 16.0) * 0.1)  # falls 1.6 m to the door's end
    door = shapely.union_all([p for m, p in _front(built) if m == "wall_garage_door"])
    assert one == 1 and door.bounds[1] == pytest.approx(-0.96, abs=0.02)  # at the door's higher side
    front = shapely.union_all([p for _, p in _front(built)])
    assert front.geom_type == "Polygon" and not front.interiors


def test_a_shop_has_none():
    assert _build(fit([End((4.0, 19.0), (0.0, 1.0))], [_house()]), kind="commercial")[1] == 0


def test_the_texture_has_a_colour_for_each_door():
    img = np.asarray(facades.draw("garage_door", 4.0), float)
    n = len(garage_doors.COLOURS)
    means = [img[:, k * 256 // n + 8:(k + 1) * 256 // n - 8].mean() for k in range(n)]
    assert means[0] == max(means) and means[-1] == min(means) and means[0] - means[-1] > 100
    assert sum(share for share, _ in garage_doors.COLOURS) == pytest.approx(1.0)
