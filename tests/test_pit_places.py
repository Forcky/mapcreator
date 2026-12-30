"""Pit boxes beside a race track with hardly a straight on it, and a grid with as many spots."""

import dataclasses

import numpy as np
import pytest

from mapcreator.core import ai_line, pit_boxes, validate
from mapcreator.core.layout import RaceGrid, RoadModel
from mapcreator.core.scene import Dummy, LocalFrame, Mesh
from mapcreator.pipeline import race_track

RADIUS, HALF = 45.0, 4.0
FRAME = LocalFrame(0.0, 0.0, 0.0)


@pytest.fixture(scope="module")
def ring():
    """A lap round a circle, anticlockwise on flat ground: tighter all the way than a box is put beside on a street."""
    n = int(2 * np.pi * RADIUS)
    s = np.linspace(0.0, 2 * np.pi * RADIUS, n + 1)
    a = s / RADIUS
    xy = RADIUS * np.column_stack([np.cos(a), np.sin(a)])
    xy[-1] = xy[0]
    flat, half = np.zeros(n + 1), np.full(n + 1, HALF)
    road = RoadModel.from_arrays(s, xy, flat, a + np.pi / 2, np.full(n + 1, 1 / RADIUS), flat, half, half, flat, flat, False)
    at = FRAME.to_ac(xy[:-1, 0], xy[:-1, 1], flat[:-1])
    line = ai_line.AiLine(pos=at, length=s[:-1], extra=np.zeros((n, ai_line.EXTRA_FIELDS)))
    corners = FRAME.to_ac(np.array([-90.0, 90, 90, -90]), np.array([-90.0, -90, 90, 90]), np.zeros(4))
    ground = Mesh("1GRASS_T000", "grass", corners, np.tile([0.0, 1.0, 0.0], (4, 1)), np.zeros((4, 2)),
                  np.array([[0, 1, 2], [0, 2, 3]]))
    return road, line, ground


def test_a_race_track_all_bends_has_boxes_inside_them(ring):
    road, line, ground = ring
    assert pit_boxes.place(road, FRAME, [ground], line, 0.0, 26) == []  # a street: cars run wide beside a bend
    race = dataclasses.replace(road, race_grid=RaceGrid.from_fact(None))
    boxes = pit_boxes.place(race, FRAME, [ground], line, 0.0, 26)
    at = np.array([b.position for b in boxes])
    assert len(boxes) > 10 and [b.name for b in boxes] == [f"AC_PIT_{k}" for k in range(len(boxes))]
    # Inside the lap, where the line bends to, and well clear of all of it.
    assert np.hypot(at[:, 0], at[:, 2]).max() <= RADIUS - HALF - 5.0 + 0.1
    apart = np.hypot(*(at[:, None, [0, 2]] - at[None, :, [0, 2]]).transpose(2, 0, 1))
    assert apart[~np.eye(len(at), dtype=bool)].min() >= pit_boxes.APART_M


def test_no_box_has_a_bank_between_it_and_the_road(ring):
    """Three of ten AI cars at Marlborough's kart track never got over one (in game, 30 Dec 2026)."""
    road, line, _ = ring
    race = dataclasses.replace(road, race_grid=RaceGrid.from_fact(None))
    a = np.linspace(0.0, 2 * np.pi, 361)
    r = np.array([0.0, RADIUS - 8.5, RADIUS - 6.5, RADIUS - 4.5, 90.0])  # a ridge between the road and the boxes inside it

    def ground(high):
        """A ridge that high beside half the lap, and none beside the rest."""
        y = np.where(a[:, None] < np.pi, [0.0, 0.0, high, 0.0, 0.0], 0.0)
        at = FRAME.to_ac((r * np.cos(a)[:, None]).ravel(), (r * np.sin(a)[:, None]).ravel(), y.ravel())
        i = (np.arange(360)[:, None] * 5 + np.arange(4)).ravel()
        tri = np.concatenate([np.column_stack([i, i + 1, i + 6]), np.column_stack([i, i + 6, i + 5])])
        return Mesh("1GRASS_T000", "grass", at, np.tile([0.0, 1.0, 0.0], (len(at), 1)), np.zeros((len(at), 2)), tri)

    def behind(boxes):
        """How many of them are on the ridge's half of the lap."""
        return sum(b.position[2] < -3.0 for b in boxes)

    def checked(boxes, mesh):
        rep = validate.Report()
        dummies = {b.name: {"matrix": np.vstack([np.eye(4)[:3], [*b.position, 1.0]])} for b in boxes}
        extra = np.zeros_like(line.extra)
        extra[:, 5:7] = HALF
        validate.pit_bank_checks(rep, "t", dummies, dataclasses.replace(line, extra=extra),
                                 validate._Cover(mesh.positions[mesh.triangles].astype(float)), np.zeros(len(boxes), dtype=bool))
        return rep.ok

    low, high = ground(0.2), ground(1.2)
    over_low = pit_boxes.place(race, FRAME, [low], line, 0.0, 26)
    assert behind(over_low) > 2 and checked(over_low, low)  # a verge a car drives over
    ditch = ground(-1.2)
    assert behind(pit_boxes.place(race, FRAME, [ditch], line, 0.0, 26)) == 0 and not checked(over_low, ditch)
    over_high = pit_boxes.place(race, FRAME, [high], line, 0.0, 26)
    assert behind(over_high) == 0 and len(over_high) > 5 and checked(over_high, high)
    assert not checked(over_low, high)


def test_a_race_track_has_a_grid_spot_for_every_box_and_a_box_for_every_spot():
    def dummies(kind, n):
        return [Dummy(f"AC_{kind}_{k}", [float(k), 0.0, 0.0], [1.0, 0.0, 0.0]) for k in range(n)]

    def names(found):
        return sorted(d.name for d in found)

    time = Dummy("AC_TIME_0_L", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0])
    three = names([*dummies("START", 3), *dummies("PIT", 3), time])
    assert names(race_track.matched([*dummies("START", 5), *dummies("PIT", 5), time], dummies("START", 3))) == three
    assert names(race_track.matched([*dummies("START", 2), *dummies("PIT", 3), time], dummies("START", 9))) == three
    left = [*dummies("PIT", 3), time]
    assert race_track.matched(left, []) is left
