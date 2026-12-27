"""Victoria's gates and fords (`providers.vic.road_points`): what is read from the service's answers, without it."""

import types

import numpy as np
import pytest
import shapely

from mapcreator.providers import parcels
from mapcreator.providers import road_points as rp
from mapcreator.providers.vic import road_points as vic

ROUTE = shapely.LineString([(0.0, 0.0), (5000.0, 0.0)])


def point(ufi, kind, x, y, structure=None):
    return {"properties": {"ufi": ufi, "feature_type_code": kind, "structure_type": structure},
            "geometry": {"type": "Point", "coordinates": [x, y]}}


def road(ufi, *xy):
    return {"properties": {"ufi": ufi}, "geometry": {"type": "MultiLineString", "coordinates": [list(xy)]}}


@pytest.fixture
def service(monkeypatch):
    """A WFS holding `points` and `roads`, answering with what touches the box; `asked` is every request."""
    held = types.SimpleNamespace(points=[], roads=[], asked=[])

    def answer(url, layer, bbox, epsg, fields, settings, **kw):
        held.asked.append((layer, bbox))
        return [f for f in (held.points if layer == vic.POINTS else held.roads)
                if shapely.box(*bbox).intersects(shapely.geometry.shape(f["geometry"]))]

    monkeypatch.setattr(parcels, "wfs_features", answer)
    return held


def test_gates_and_fords_near_the_route_come_with_the_roads_through_them(service):
    service.points = [point(1, "gate", 1000, 4), point(2, "ford", 3000, -3), point(3, "bridge", 1500, 0),
                      point(4, "gate", 1200, 40)]
    service.roads = [road(10, (0, 4), (1000, 4)), road(11, (1000, 4), (2000, 4)), road(12, (3000, -3), (3000, 90)),
                     road(13, (1000, 8), (1500, 8))]
    gate, ford = vic.near(ROUTE, 28355, None)
    assert (gate["id"], gate["kind"], gate["xy"]) == (1, "gate", (1000.0, 4.0))
    assert (ford["id"], ford["kind"]) == (2, "ford")
    assert len(gate["roads"]) == 2 and len(ford["roads"]) == 1  # 4 m away is another road
    assert all(isinstance(r, np.ndarray) and r.shape[1] == 2 for r in gate["roads"])


def test_a_gate_of_the_grids_own_code_is_a_cattle_grid(service):
    service.points = [point(1, "gate", 1000, 0, "3"), point(2, "gate", 1100, 0, "8"), point(3, "bridge", 1200, 0, "3")]
    assert [(p["id"], p["kind"]) for p in vic.near(ROUTE, 28355, None)] == [(1, "cattle_grid"), (2, "gate")]


def test_a_point_in_two_boxes_is_read_once_and_roads_are_asked_for_only_round_the_points(service):
    service.points = [point(1, "gate", vic.BOX_M, 0)]
    assert [p["id"] for p in vic.near(ROUTE, 28355, None)] == [1]
    layers = [layer for layer, _ in service.asked]
    assert layers.count(vic.POINTS) == 3 and layers.count(vic.ROADS) == 1
    service.points, service.asked = [], []
    assert vic.near(ROUTE, 28355, None) == []
    assert vic.ROADS not in [layer for layer, _ in service.asked]


def test_a_route_in_victoria_asks_victoria_and_a_failure_leaves_it_out(monkeypatch, caplog):
    def down(*a, **kw):
        raise parcels.ServiceError("down")

    monkeypatch.setattr(parcels, "wfs_features", down)
    route = np.array([[360000.0, 5800000.0], [361000.0, 5800000.0]])
    assert rp.near(route, 28355, None, (vic.ROAD_POINTS,)) == []
    assert "Vicmap Transport" in caplog.text


def test_victoria_is_among_the_states_with_road_points():
    from mapcreator import regions

    assert [p.source for p in regions._mainland_road_points()] == ["nsw", "vic"]
    assert "vic" in regions.australia(54).road_points_attributions
