"""Hillclimbs: race tracks with two ends, driven one car at a time from a start line to a finish line."""

import types

import numpy as np
import pytest
import shapely

from mapcreator.core import layout, race
from mapcreator.core.race import markings, ripple_strips, rubber, start_lights
from mapcreator.core.scene import LocalFrame
from mapcreator.pipeline import race_track
from mapcreator.providers import venues

FORWARD, REVERSE = layout.Layout("forward", False, "forward"), layout.Layout("reverse", True, "reverse")
START, FINISH, END, HALF = 20.0, 620.0, 700.0, 2.5
WAY, LANE, ROAD, OTHER = 11, 12, 13, 14


@pytest.fixture
def climb():
    """A narrow road north for 300 m, round to the east, and 300 m on, uphill at 10%, with its AI line down the middle."""
    r, a = 60.0, np.linspace(0, np.pi / 2, 95)
    xy = np.vstack([np.column_stack([np.zeros(300), np.arange(300.0)]),
                    np.column_stack([r - r * np.cos(a), 300 + r * np.sin(a)]),
                    np.column_stack([np.arange(61.0, 366.0), np.full(305, 300 + r)])])
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    step = np.gradient(xy, axis=0)
    heading = np.unwrap(np.arctan2(step[:, 1], step[:, 0]))
    curvature, flat = np.gradient(heading, s), np.zeros(len(s))
    road = shapely.LineString(xy).buffer(HALF)
    ctx = race.Context(s, xy, 0.1 * s, heading, curvature, flat + HALF, flat + HALF, flat, flat, LocalFrame(0, 0, 0),
                       lambda e, n: np.full(np.shape(e), 0.0), START, road, corners=race.corners(s, curvature, START, False),
                       road=road, finish_m=FINISH)
    extra = np.zeros((len(s), 18))
    extra[:, 0], extra[:, 4] = np.linspace(5, 30, len(s)), 1000.0
    ctx.line = types.SimpleNamespace(pos=np.column_stack([xy[:, 0], 0.1 * s, -xy[:, 1]]), length=s, lap=s[-1], extra=extra)
    return ctx


def venue(**facts):
    return race.Venue(1, "Made up", facts=facts)


def test_it_has_two_painted_lines_and_no_grid_boards_strips_or_lights(climb):
    climb.records["markings"] = markings.plan(venue(), climb)
    built = markings.layout(climb, FORWARD)
    assert [r["kind"] for r in built.records] == ["start_line", "finish_line"]
    lines = next(m for m in built.meshes if m.name == f"{markings.PAINT_MESH}_LINE")
    along = [climb.station(x, -z)[0] for x, _, z in lines.positions.astype(float)]
    assert min(along) == pytest.approx(START - markings.LINE_W_M / 2, abs=0.02)
    assert max(along) == pytest.approx(FINISH + markings.LINE_W_M / 2, abs=0.02)
    assert all(min(abs(d - START), abs(d - FINISH)) < 0.2 for d in along)
    assert start_lights.plan(venue(), climb) == [] and ripple_strips.plan(venue(), climb) == []


def test_the_rubber_stops_at_its_ends(climb):
    band, = rubber.layout(climb, FORWARD).meshes
    tri = band.positions.astype(float)[band.triangles]
    assert np.hypot(*(tri - np.roll(tri, 1, axis=1))[:, :, [0, 2]].transpose(2, 0, 1)).max() < 8  # none back to the start


def road_model(length, **kw):
    s = np.arange(0.0, length + 1)
    flat = np.zeros(len(s))
    return layout.RoadModel.from_arrays(s, np.column_stack([s, flat]), flat, flat, flat, flat, flat + HALF, flat + HALF, flat,
                                        flat, False, **kw)


def test_its_gates_stand_on_its_own_lines():
    road = road_model(800)
    road.run_between(45.0, 652.0)
    assert layout.gate_distances(road) == (45.0, 652.0)
    assert min(d for _, d, _ in layout.spawn_spots(road)) > 7


def test_a_start_at_the_road_s_end_leaves_room_for_one_car_and_the_finish_for_its_stop():
    road = road_model(700)
    road.run_between(2.0, 690.0)
    assert layout.gate_distances(road) == (layout.START_LEAST_M, 700 - layout.GATE_FROM_END_M)
    spots = layout.spawn_spots(road)
    assert {name.rsplit("_", 1)[0] for name, *_ in spots} == {"AC_PIT", "AC_START", "AC_HOTLAP_START"}
    assert all(0 < d < layout.START_LEAST_M for _, d, _ in spots)


def test_the_first_car_of_a_start_further_in_still_stands_in_the_middle():
    """A road's own long grid has pairs from the front; a hillclimb's cars leave one at a time."""
    road = road_model(1500)
    assert layout.grid(road)[0][1] > 0  # as any road's
    road.run_between(120.0, 1400.0)
    assert layout.grid(road)[0] == (120.0 - layout.SPAWN_BEFORE_GATE_M, 0.0)
    assert len(layout.grid(road)) == layout.GRID_MAX
    assert layout.queue_m(road) == 0


# -- its ways ----------------------------------------------------------------------------------------------------------

def osm(*ways):
    """Ways along n = 0, each point's node numbered by how far along it is."""
    nodes = {x for _, points, _ in ways for x, _ in points}
    return {"elements": [*({"type": "node", "id": x + 1, "lon": x, "lat": 0} for x in sorted(nodes)),
                         *({"type": "way", "id": way, "nodes": [x + 1 for x, _ in points], "tags": tags}
                           for way, points, tags in ways)]}


ROADS = osm((ROAD, ((400, 0), (500, 0)), {"highway": "residential", "name": "Hill Road", "maxspeed": "50"}),
            (OTHER, ((500, 0), (900, 0)), {"highway": "residential"}))
RACEWAYS = osm((LANE, ((0, 0), (100, 0)), {"highway": "service", "name": "Paddock"}),
               (WAY, ((100, 0), (400, 0)), {"highway": "raceway", "name": "Climb", "oneway": "yes"}))
FLAT = types.SimpleNamespace(transform=lambda lon, lat: (np.asarray(lon, float), np.asarray(lat, float)))


def tags(points, monkeypatch):
    monkeypatch.setattr(venues, "HILLCLIMBS", {WAY: (LANE, WAY, ROAD)})
    found = race_track.with_lanes(ROADS, RACEWAYS, np.array(points, float), FLAT)
    return {e["id"]: e["tags"] for e in found["elements"] if e["type"] == "way"}


def test_the_lanes_to_and_from_a_climb_are_driven_with_it(monkeypatch):
    got = tags([(5, 0), (250, 0), (480, 0)], monkeypatch)
    assert set(got) == {WAY, LANE, ROAD, OTHER} and got[OTHER] == {"highway": "residential"}
    assert all(got[w]["highway"] == "raceway" for w in (WAY, LANE, ROAD)) and "maxspeed" not in got[ROAD]
    assert got[WAY] == {"highway": "raceway", "name": "Climb", "oneway": "yes"}


def test_a_piece_the_map_hasnt_got_comes_with_the_climb(monkeypatch):
    """Harewood's last corner: its nodes go on from the climb's end."""
    monkeypatch.setattr(venues, "joins", lambda key: [{"way": 7, "nodes": [(401, 400, 0), (9001, 400, 90)]}])
    got = tags([(5, 0), (250, 0), (400, 80)], monkeypatch)
    assert got[7] == {"highway": "raceway", "surface": "asphalt"}


def test_a_road_that_goes_on_past_a_climb_keeps_its_own_roads(monkeypatch):
    assert set(tags([(5, 0), (250, 0), (800, 0)], monkeypatch)) == {ROAD, OTHER}


@pytest.mark.parametrize("way", venues.HILLCLIMBS)
def test_a_hillclimb_has_a_start_and_a_finish(way):
    facts = venues.load(way)
    assert {"name", "width", "start_line", "finish_line"} <= set(facts)
    assert venues.circuit(way) == way and all(venues.circuit(w) == way for w in venues.HILLCLIMBS[way])
