"""The race tracks the map page offers by name (`providers.venues.catalogue`) and the laps kept for them."""

import re
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest
import shapely
from fastapi.testclient import TestClient

from mapcreator.job import MAX_WAYPOINTS, Job, Waypoint
from mapcreator.providers import venues
from mapcreator.providers.venues.catalogue import AUSTRALIA, EVERY, TRACKS
from mapcreator.providers.venues.laps import LAPS
from mapcreator.regions import COUNTRIES, job_region
from mapcreator.service.api import create_app
from mapcreator.service.routing import CatalogueRouter, NoRoute
from mapcreator.service.settings import ServiceSettings

TOKEN = "w" * 40
MODULES = sorted(p.stem for p in Path(venues.__file__).parent.glob("w[0-9]*.py"))


class NoRoads:
    """A router that knows no road, as the car router knows no raceway."""

    def __init__(self):
        self.asked = 0

    def preview(self, waypoints, *, circuit=False):
        self.asked += 1
        raise NoRoute("No road here.")


def metres(track, points):
    to_xy = job_region(track.waypoints).to_xy()
    return np.column_stack(to_xy.transform(*np.asarray(points, dtype=float).T))


def test_every_track_has_a_lap_and_every_lap_a_track():
    keys = [t.key for t in EVERY]
    assert len(set(keys)) == len(keys) and set(keys) == set(LAPS)
    assert all(re.fullmatch(r"[a-z0-9-]{1,40}", k) for k in keys)  # as app.js reads an address
    assert len({t.name for t in EVERY}) == len(EVERY)


@pytest.mark.parametrize("track", EVERY, ids=lambda t: t.key)
def test_a_tracks_points_are_a_job_on_its_own_lap(track):
    """Points that no longer lie on the kept lap mean the script wasn't run after they changed."""
    Job(track_id="t", waypoints=track.waypoints, circuit=not track.climb, layouts="forward")
    assert len(track.waypoints) <= MAX_WAYPOINTS
    lap = metres(track, track.preview["coordinates"])
    assert track.climb or np.hypot(*(lap[0] - lap[-1])) < 1
    assert np.hypot(*np.diff(lap, axis=0).T).sum() == pytest.approx(track.preview["length_m"], rel=0.005)
    points = metres(track, [(w.lon, w.lat) for w in track.waypoints])
    assert shapely.distance(shapely.LineString(lap), shapely.points(points)).max() < 15
    at = [shapely.LineString(lap).project(shapely.Point(p)) for p in (points if track.climb else points[1:-1])]
    assert at == sorted(at)  # in the order it's driven


@pytest.mark.parametrize("track", EVERY, ids=lambda t: t.key)
def test_a_track_says_which_country_it_is_in(track):
    region = job_region(track.waypoints)
    if track.country == AUSTRALIA:
        assert region.key.startswith(("au", "tas"))
    else:
        own = getattr(import_module(f"mapcreator.regions.{track.country}"), track.country.upper())
        assert region in (own if isinstance(own, tuple) else (own,))  # the USA is ten, side by side


def test_only_tracks_in_countries_that_are_open_are_offered():
    assert {t.country for t in TRACKS} <= {AUSTRALIA, *(c for c, is_open in COUNTRIES.items() if is_open)}
    assert "hampton-downs" in {t.key for t in TRACKS}
    assert all(t.offered or t not in TRACKS for t in EVERY)


def test_a_hillclimb_is_listed_and_answered_as_a_road_with_two_ends():
    climbs = [t for t in TRACKS if t.climb]
    assert climbs and all(t.listed()["climb"] and "Hillclimb" in t.name for t in climbs)
    roads = NoRoads()
    for track in climbs:
        assert CatalogueRouter(roads).preview(track.waypoints) == track.preview
    assert roads.asked == 0


# Indianapolis' road course goes down the front straight the other way from the oval: each has the other's line under it.
CROSSED_BACKWARDS = {"indianapolis-gp": 588780335, "indianapolis": 588780271}


@pytest.mark.parametrize("track", EVERY, ids=lambda t: t.key)
def test_a_lap_goes_the_way_its_start_line_is_crossed(track):
    """A venue's start line is given driver's left first, so it says which way the track is raced."""
    lap = metres(track, track.preview["coordinates"])
    to_xy = job_region(track.waypoints).to_xy()
    for way in (int(name[1:]) for name in MODULES):
        line = venues.load(way, to_xy).get("start_line")
        if not line or way == CROSSED_BACKWARDS.get(track.key):
            continue
        left, right = np.asarray(line["xy"])[[0, -1]]
        mid = (left + right) / 2
        a, b = lap[:-1], lap[1:]
        f = np.clip(((mid - a) * (b - a)).sum(1) / np.maximum(((b - a) ** 2).sum(1), 1e-9), 0, 1)
        d = np.hypot(*(a + (b - a) * f[:, None] - mid).T)
        if d.min() > 10:
            continue
        k = int(d.argmin())
        along, across = b[k] - a[k], right - left
        assert along[0] * across[1] - along[1] * across[0] < 0


def test_every_venue_with_facts_is_offered():
    """A track worth keeping facts for is one people look for."""
    said = " ".join(lap["race_track"]["message"] for lap in LAPS.values() if "race_track" in lap)
    for name in MODULES:
        way = int(name[1:])
        kind = "hillclimb" if way in venues.HILLCLIMBS else "race track"
        assert f"{venues.load(way)['name']['value']} is built as a {kind}" in said, name


def test_no_two_points_of_the_pieces_we_draw_share_a_number():
    """Pieces join where they share a point's number, so one used twice would tie two places together."""
    for module in MODULES:
        joins = getattr(import_module(f"mapcreator.providers.venues.{module}"), "JOINS", {})
        places = {}
        for way in [*joins.get("ways", ()), *joins.get("beside", ())]:
            for number, lon, lat in way["nodes"]:
                places.setdefault(number, set()).add((round(lon, 6), round(lat, 6)))
        assert not {n: at for n, at in places.items() if len(at) > 1}, module


def test_a_named_track_is_answered_without_a_router_and_anything_else_by_it():
    roads = NoRoads()
    router = CatalogueRouter(roads)
    track = TRACKS[0]
    assert router.preview(track.waypoints, circuit=True) == track.preview and roads.asked == 0
    with pytest.raises(NoRoute):
        router.preview(track.waypoints)  # the same points, but not as a lap
    moved = [Waypoint(lon=w.lon + 0.0001, lat=w.lat) for w in track.waypoints]
    with pytest.raises(NoRoute):
        router.preview(moved, circuit=True)
    assert roads.asked == 2


def test_a_listed_track_can_be_previewed_and_built(tmp_path):
    app = create_app(ServiceSettings(db_path=tmp_path / "jobs.sqlite3", storage_dir=tmp_path / "downloads",
                                     ip_salt="s", worker_token=TOKEN, route_guide=True), router=NoRoads())
    client = TestClient(app)
    listed = client.get("/api/race-tracks").json()
    assert [t["key"] for t in listed] == [t.key for t in TRACKS]
    track = next(t for t in listed if t["key"] == "symmons-plains")
    assert track["layouts"] == ["Car circuit", "Bus stop circuit"]
    preview = client.post("/api/route-preview", json={"waypoints": track["waypoints"], "circuit": True}).json()
    assert preview["race_track"]["layouts"] == track["layouts"] and preview["length_m"] == track["length_m"]

    auth = {"Authorization": f"Bearer {TOKEN}"}
    client.post("/api/worker/claim", json={"builds": ["circuit"]}, headers=auth)
    job = {"track_id": "symmons_plains_raceway", "waypoints": track["waypoints"], "circuit": True, "layouts": "forward"}
    assert client.post("/api/jobs", json={"job": job}).status_code == 201
    claimed = client.post("/api/worker/claim", json={"builds": ["circuit"]}, headers=auth).json()["job"]
    sent, got = ([(w["lon"], w["lat"]) for w in points] for points in (track["waypoints"], claimed["waypoints"]))
    assert np.allclose(sent, got, atol=2e-6)
    assert len(claimed["guide"]) == len(track["waypoints"]) - 1 and sum(map(len, claimed["guide"])) > 5
