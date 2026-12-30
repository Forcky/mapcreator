"""A race track whose lap passes over itself on a bridge, as PF International's kart track does."""

import dataclasses

import numpy as np
import pytest
import shapely
from scipy.spatial import cKDTree
from test_circuit import E0, EMPTY, N0, STAGES, at, made_up_region, no_land_cover, osm

from mapcreator import config
from mapcreator.core import bridges, circuit, kn5, mesh, race, validate
from mapcreator.core.race import pit_lane
from mapcreator.job import Job
from mapcreator.pipeline import mesh_stage, profile_stage, route_stage
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.providers import venues
from mapcreator.providers.esa import worldcover
from mapcreator.providers.osm import graph as osm_graph
from mapcreator.providers.osm import roads as osm_roads

RACEWAY = {"highway": "raceway", "name": "Test Raceway", "oneway": "yes", "surface": "asphalt", "width": "8"}
BRIDGE = RACEWAY | {"bridge": "yes", "layer": "1"}
UP_M, LOW_M = 5.0, 100.0


def _eight(n=240):
    """A lap like an 8 lying down, 1.5 km round: over the middle first (its first point is there), then under it."""
    t = np.linspace(0.0, 2 * np.pi, n + 1)
    xy = np.column_stack([300 * np.sin(t), 150 * np.sin(2 * t)])
    xy[[0, -1]] = 0.0
    return xy


LAP = _eight()
HALF_WAY = len(LAP) // 2


def lap_ways():
    """Its bridge, 25 m long, and the road that goes on from it round under it and back. The two share no node."""
    d = LAP[1] / np.hypot(*LAP[1])
    ends = [-12.5 * d, 12.5 * d]
    under = [p for p in LAP[3:-3] if np.hypot(*p) > 1.0]
    return osm((ends, BRIDGE), ([ends[1], *under, ends[0]], RACEWAY))


class Ground:
    """Flat, with the road over the bridge on a bank, and the bank there under the bridge too, as a survey that keeps the
    deck has it. `up_m`: how high."""

    def __init__(self, up_m=UP_M):
        self._at = np.arange(-160.0, 160.5, 1.0)
        nearest = np.concatenate([LAP[-32:-1], LAP[:32]])
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(nearest, axis=0).T))])
        s -= s[31]
        line = np.column_stack([np.interp(self._at, s, nearest[:, k]) for k in (0, 1)]) + [E0, N0]
        self._tree, self._up = cKDTree(line), up_m

    def load_corridor(self, *a, **k):
        pass

    def sample(self, x, y):
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        off, k = self._tree.query(np.column_stack([x.ravel(), y.ravel()]))
        crest = self._up * (0.5 + 0.5 * np.cos(np.pi * self._at[k] / 160.0))
        return (LOW_M + np.maximum(crest - np.maximum(off - 6.0, 0.0) / 1.5, 0.0)).reshape(x.shape)


def facts(way, to_xy=None):
    made_up = {"source": "made up", "licence": "none", "estimated": False}
    return {"over_itself": {"value": True, **made_up}, "karts": {"value": True, **made_up}}


def build(root, m, ground, stages=STAGES):
    def region(waypoints):
        return dataclasses.replace(made_up_region(waypoints), elevation=lambda s: ground)

    for stage in STAGES:
        if hasattr(stage, "job_region"):
            m.setattr(stage, "job_region", region)
    for name in ("for_bbox", "railways_and_paths_for_bbox", "road_nodes_for_bbox", "track_nodes_for_bbox"):
        m.setattr(osm_roads, name, lambda *a, **k: EMPTY)
    m.setattr(osm_roads, "service_ways_for_bbox", lambda *a, **k: lap_ways())
    m.setattr(osm_roads, "tracks_for_bbox", lambda *a, **k: (lap_ways(), True))
    m.setattr(osm_roads, "venue_for_bbox", lambda *a, **k: [])
    m.setattr(worldcover, "WorldCover", no_land_cover)
    work = WorkDir(root)
    points = [at(*LAP[i]) for i in (60, 90, 150, 180, 210, 30, 60)]
    job = Job(track_id="eight", waypoints=points, circuit=True)
    settings = dataclasses.replace(config.load(), meta_canopy=False)
    return work, {s.__name__.rpartition(".")[2]: s.run(job, settings, work) for s in stages}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    with pytest.MonkeyPatch.context() as m:
        m.setattr(venues, "load", facts)
        yield build(tmp_path_factory.mktemp("eight"), m, Ground())


def test_the_lap_builds_with_its_lower_road_open_under_the_bridge(built):
    work, results = built
    assert results["validate_stage"]["ok"], results["validate_stage"]
    c = work.arrays(profile_stage.STAGE, "centreline.npz")
    ((_, low, top),) = bridges.own_meetings(c["s"], c["xy"], c["bridge"])
    assert c["z"][top] == pytest.approx(LOW_M + UP_M, abs=0.2) and c["z"][low] == pytest.approx(LOW_M, abs=0.2)
    (plan,) = work.read_json(mesh_stage.STAGE, "bridges.json")["bridges"]
    assert plan["look"] == "open" and plan["gap_max_m"] == pytest.approx(UP_M, abs=0.3)
    (track,) = (work.root / "05_track").glob("eight")
    data = validate._merged([kn5.read(f) for f in track.glob("*.kn5")])
    assert not len(validate.ground_over_road(data))  # nor any ripple strip, up on the deck's edge
    for n in data["nodes"]:
        if n["name"].startswith("RUBBER"):  # the lower road's isn't on the deck
            assert np.ptp(n["vertices"]["pos"][:, 1][n["indices"].reshape(-1, 3)], axis=1).max() < 0.5


def test_the_lap_is_refused_where_the_heights_show_no_bridge(tmp_path, monkeypatch):
    monkeypatch.setattr(venues, "load", facts)
    with pytest.raises(osm_graph.RouteError) as e:
        build(tmp_path, monkeypatch, Ground(1.0), (route_stage, profile_stage))
    assert e.value.kind == "crosses_itself" and np.hypot(*(np.asarray(e.value.xy) - [E0, N0])) < 2.0


def test_only_a_track_known_to_pass_over_itself_may(tmp_path, monkeypatch):
    monkeypatch.setattr(venues, "load", lambda way, to_xy=None: {})
    with pytest.raises(osm_graph.RouteError) as e:
        build(tmp_path, monkeypatch, Ground(), (route_stage,))
    assert e.value.kind == "crosses_itself"


def test_a_lap_passes_over_itself_only_between_two_levels_and_away_from_a_shared_node():
    level = np.zeros(len(LAP) - 1, int)
    xy = LAP + [0.0, 0.0]
    xy[HALF_WAY] = [0.7, -0.7]  # the lower road's node stands a metre off the upper one's
    rolled = np.vstack([xy[30:-1], xy[:31]])
    meets, over = circuit.crosses_itself(rolled, level)
    assert len(meets) == 1 and not over
    upper = np.isin(np.arange(len(level)), np.arange(len(LAP) - 1 - 34, len(LAP) - 1 - 26))
    meets, over = circuit.crosses_itself(rolled, upper.astype(int))
    assert not meets and len(over) == 1


def test_the_ground_round_a_lap_that_passes_over_itself_leaves_none_of_it_out():
    """GEOS takes a closed line for a ring, and one shaped like an 8 has no inside."""
    line = circuit.unringed(LAP)
    assert circuit.is_closed(line) and np.abs(line - LAP).max() < 1e-6
    assert shapely.covers(mesh._corridor(LAP, 100.0), shapely.LineString(LAP))
    assert shapely.LineString(line).buffer(100.0).area > 0.98 * shapely.union_all(
        [shapely.LineString(LAP[i:i + 2]).buffer(100.0) for i in range(len(LAP) - 1)]).area
    oval = LAP[:HALF_WAY + 1]
    assert np.array_equal(circuit.unringed(oval), oval)


def test_a_bridge_over_the_pit_lane_is_no_step_in_it():
    t = np.arange(0.0, 100.0)
    h = np.where((t >= 40) & (t < 52), 105.0, 100.0)
    over = pit_lane._overhead(t, h)
    assert np.flatnonzero(over).tolist() == list(range(40, 52))
    assert not pit_lane._overhead(t, np.where(t >= 40, 105.0, 100.0)).any()  # a wall it climbs, not a bridge
    assert race.OVERHEAD_M < profile_stage.OWN_GAP_M
