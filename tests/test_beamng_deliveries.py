"""BeamNG's delivery missions: a truck and a trailer to take along the road (`core/beamng/deliveries.py`)."""

import dataclasses
import json

import numpy as np
import pytest

from mapcreator.core.beamng import deliveries, turn_over
from mapcreator.pipeline import beamng_level, beamng_track
from tests.test_beamng import PICTURES, straight


def way_along(back=False, length=6000.0, **more):
    y, on = {"start": length - 100, "finish": 100.0} if back else {"start": 100.0, "finish": length - 100}, -1 if back else 1
    at = (np.array([-2.0 * on, y["start"], 0.0]), np.array([0.0, on, 0.0]))
    return beamng_track.Way("forward", {k: np.array([[-4.0, v, 0], [4, v, 0]]) for k, v in y.items()}, at, None, seconds=200, **more), y, on


def bend(radius: float, length=3000.0):
    """A road that turns by 90 degrees half way: (s, xy)."""
    turn = radius * np.pi / 2
    s = np.arange(0, 2 * length + turn, 1.0)
    heading = np.clip((s - length) / radius, 0, np.pi / 2)
    return s, np.column_stack([np.cumsum(np.cos(heading)), np.cumsum(np.sin(heading))])


@pytest.mark.parametrize("back", [False, True])
def test_a_load_goes_to_the_other_end_of_the_road(tmp_path, back):
    route, level = straight(6000.0, 1.0), beamng_level.Level("a_road", tmp_path / "levels" / "a_road")
    way, y, on = way_along(back)
    short = dataclasses.replace(way, key="short", gates=way.gates | {"finish": way.gates["start"] + (0, on * 1500.0, 0)})
    lap = dataclasses.replace(way, key="lap", gates={"line": way.gates["start"]})
    assert beamng_level._deliveries(level, route, "A road", [way, short, lap], PICTURES, []) == 1
    missions, road = tmp_path / "gameplay/missions/a_road", np.array([[0.0, 0.0, 0.0, 7.0], [0.0, 6000.0, 0.0, 7.0]])
    assert deliveries.problems(missions, "a_road", [road]) == []
    folder = missions / "delivery/forward"
    about, told = (lambda a: (a, a["missionTypeData"]))(json.loads((folder / "info.json").read_text()))
    group, truck, trailer = (json.loads(line) for line in (folder / "vehicles.prefab.json").read_text().splitlines())
    rig = deliveries.GOODS[0]
    assert group["class"] == "SimGroup" and truck["internalName"] == "player" and truck["partConfig"] == f"vehicles/{rig.model}/{rig.config}.pc"
    # The truck faces the way it'll be driven, in the lane on the left, with its trailer behind it; its own axes are left, back and up.
    axes = np.array(truck["rotationMatrix"]).reshape(3, 3)
    assert axes[1][1] == pytest.approx(-on, abs=1e-3) and axes[0][0] == pytest.approx(-on, abs=1e-3) and np.linalg.det(axes) == pytest.approx(1, abs=1e-4)
    assert trailer["rotationMatrix"] == truck["rotationMatrix"]
    apart = axes @ np.subtract(trailer["position"], truck["position"])
    assert apart == pytest.approx(rig.offset, abs=0.01) and truck["position"][0] * on < -1
    assert abs(truck["position"][1] - y["start"]) > rig.long_m  # all of it's on the road
    assert truck["position"][2] == pytest.approx(truck["position"][1] / 100 + rig.stands, abs=0.02)
    assert told["targetPos"][1] == y["finish"] and told["targetScl"] == pytest.approx(19.9, abs=0.1) and told["autoCouple"] and not told["timeLimitActive"]
    assert len(told) == 24 and told["goldTime"] < told["silverTime"] < told["bronzeTime"] < told["availableTime"]
    assert about["setupModules"]["vehicles"] == {"enabled": False} and "5.8 km" in told["introMessage"]
    marks = abs(about["startTrigger"]["pos"][1] - y["start"])
    assert marks == pytest.approx(beamng_level.DELIVERY_MARK_M, abs=1)

    # A mistake is told of.
    told["targetPos"] = [500, 500, 0]
    (folder / "info.json").write_text(json.dumps(about))
    (folder / "vehicles.prefab.json").write_text("\n".join(json.dumps(o) for o in (group, truck)))
    found = "\n".join(deliveries.problems(missions, "another", [road]))
    for words in ("another level", "no truck or no load", "ends away from any road"):
        assert words in found
    (folder / "preview.jpg").unlink()
    assert deliveries.problems(missions, "a_road", [road]) == ["the delivery forward has no preview.jpg"]


def test_a_tanker_takes_fuel_to_the_furthest_petrol_station_on_the_road(tmp_path):
    route, level = straight(6000.0, 1.0), beamng_level.Level("a_road", tmp_path / "levels" / "a_road")
    way, *_ = way_along()
    pumps = [(np.array([x, y, 0.0]), np.array([0, 1])) for x, y in ((15, 900.0), (15, 3000.0), (-20, 4000.0), (300, 5000.0))]
    assert beamng_level._deliveries(level, route, "A road", [way], PICTURES, pumps) == 1
    folder = tmp_path / "gameplay/missions/a_road/delivery/forward"
    about = json.loads((folder / "info.json").read_text())
    assert about["missionTypeData"]["targetPos"][1] == 4000 and "petrol station" in about["name"] and "petrol station, 3.9 km" in about["description"]
    assert '"vehicles/tanker/petroleum_3.pc"' in (folder / "vehicles.prefab.json").read_text()


def test_the_load_is_one_that_gets_along_the_road():
    def rig(radius=400.0, climb=0.0, wide=7.0, fuel=False, one_way=False):
        s, xy = bend(radius)
        return deliveries.rig_for(s, xy, climb * s, np.full(len(s), wide), np.full(len(s), one_way), fuel)

    semi, lorry, car = deliveries.GOODS
    assert (rig(), rig(radius=18), rig(radius=8)) == (semi, lorry, car)
    assert (rig(climb=0.09), rig(climb=0.2), rig(climb=-0.2)) == (lorry, car, semi)
    assert (rig(wide=6), rig(wide=4), rig(wide=4, one_way=True)) == (lorry, car, semi)
    assert (rig(radius=8, wide=12), rig(radius=14, wide=14)) == (lorry, semi)  # it swings out where the road is wide
    assert rig(fuel=True) == deliveries.FUEL and rig(radius=8, fuel=True) is None


def test_how_long_a_driver_takes_with_a_load():
    s, xy = bend(400.0)
    flat, up = (deliveries.seconds(s, xy, climb * s, deliveries.GOODS[0]) for climb in (0.0, 0.06))
    assert s[-1] / 25 < flat < s[-1] / 15 and up > 1.5 * flat  # and it crawls up a hill
    s, xy = bend(20.0)
    assert deliveries.seconds(s, xy, 0 * s, deliveries.GOODS[0]) / s[-1] > flat / (6000 + 200 * np.pi)


def test_a_load_counts_at_the_speed_it_goes_past():
    """It has to be there for a second. A small trailer that came by at 100 km/h didn't count within 8 m."""
    s, xy = bend(400.0)
    for rig in (*deliveries.GOODS, deliveries.FUEL):
        assert 2 * deliveries.within(s, xy, rig) - rig.offset[1] > min(rig.fastest, 100 / 3.6)
    s, xy = bend(12.0, length=20.0)
    on = s <= 20 + 12 * np.pi / 2  # it ends in a tight bend, where it's slow
    assert deliveries.within(s[on], xy[on], deliveries.GOODS[2]) < 8.8


def test_a_rig_stands_where_the_road_is_straight():
    s, xy = bend(40.0, length=60.0)
    k = deliveries.start(s, xy, 0 * s, 20.0, within_m=60.0)
    assert s[k] <= 62  # before the bend
    way = xy[k] - xy[k - 20]
    assert abs(way[1]) < 0.01 * way[0]


def test_the_trailer_is_behind_its_truck_where_cars_keep_right():
    """Such a level is built turned over, and each of its files is turned over again: a trailer that stood 0.8 m to the left of its truck's
    own place would be on the other side of it."""
    rig = deliveries.GOODS[0]
    made = deliveries.vehicles(rig, np.array([10.0, 20.0, 3.0]), np.array([3.0, 4.0, 0.2]), mirrored=True)
    over = turn_over.turned("gameplay/missions/a_road/delivery/forward/vehicles.prefab.json", "\n".join(json.dumps(o) for o in made))
    _, truck, trailer = (json.loads(line) for line in over.splitlines())
    axes = np.array(truck["rotationMatrix"]).reshape(3, 3)
    assert truck["position"][0] == -10 and axes[1][:2] == pytest.approx(np.array([3, -4]) / np.linalg.norm([3, 4, 0.2]), abs=1e-3)
    assert axes @ np.subtract(trailer["position"], truck["position"]) == pytest.approx(rig.offset, abs=0.01)
    assert np.linalg.det(axes) == pytest.approx(1, abs=1e-4)
