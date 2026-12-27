"""The overhead wires over electric railways (`core.rail_wires`): which tracks have them, where the masts and portals stand, what
they keep off, and the wires' heights on the rails as drawn."""

from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from mapcreator.core import rail_wires as rw
from mapcreator.core import streets
from mapcreator.core.scene import LocalFrame

FRAME = LocalFrame(0.0, 0.0, 0.0)
ROUTE = np.column_stack([np.arange(0.0, 601.0, 2.0), np.zeros(301)])  # due east


def doc(*tracks, **tags):
    return {"lines": [[{"way_id": k + 1, "xy": [list(p) for p in xy], "railway": "rail", "bridge": False, "electrified": True,
                        **tags}] for k, xy in enumerate(tracks)], "meets": []}


def straight(y, x0=0.0, x1=600.0):
    return [(x0, y), (x1, y)]


def masts(planned):
    return np.array([p for sup in planned.supports for p in sup.masts]).reshape(-1, 2)


def flat(h):
    return lambda e, n: np.full(np.shape(e), float(h))


# -- where they stand ---------------------------------------------------------------------------------------------------

def test_two_tracks_have_a_mast_either_side_of_the_pair():
    planned = rw.plan(doc(straight(40.0), straight(44.0)), ROUTE)
    p = masts(planned)
    assert {sup.kind for sup in planned.supports} == {rw.MAST}
    assert np.unique(p[:, 1].round(2)).tolist() == [36.8, 47.2]
    assert np.allclose(np.diff(np.unique(p[:, 0].round(1))), rw.SPACING_M)
    for sup in planned.supports:  # each holds the wire of the track beside it
        assert [abs(q[1] - sup.masts[0][1]) for q in sup.holds] == [pytest.approx(rw.MAST_M)]
    assert [np.ptp(w[:, 0]) for w in planned.wires] == [pytest.approx(600.0)] * 2


def test_a_single_track_has_masts_on_one_side():
    planned = rw.plan(doc(straight(40.0)), ROUTE)
    assert len(planned.supports) == 13 and len(np.unique(masts(planned)[:, 1].round(2))) == 1


def test_three_tracks_have_a_beam_across_them():
    planned = rw.plan(doc(straight(40.0), straight(44.0), straight(48.0)), ROUTE)
    assert {sup.kind for sup in planned.supports} == {rw.PORTAL} and len(planned.wires) == 3
    assert all(sorted(p[1] for p in sup.masts) == [pytest.approx(36.8), pytest.approx(51.2)] for sup in planned.supports)
    assert all(len(sup.holds) == 3 for sup in planned.supports)


def test_a_yards_beam_has_a_mast_between_the_tracks_in_its_middle():
    rows = [25.0 + 5.6 * k for k in range(8)]  # Elimbah's eight, 39 m across: none was held up at first
    planned = rw.plan(doc(*map(straight, rows)), ROUTE)
    assert {sup.kind for sup in planned.supports} == {rw.PORTAL} and len(planned.wires) == 8
    assert all([p[1] for p in sup.masts] == [pytest.approx(v) for v in (67.4, 21.8, 44.6)] for sup in planned.supports)
    close = rw.plan(doc(*(straight(25.0 + 4.0 * k) for k in range(8))), ROUTE)  # no room for one: the beam goes across
    assert {len(sup.masts) for sup in close.supports} == {2} and len(close.wires) == 8


def test_tracks_far_apart_are_two_lines():
    planned = rw.plan(doc(straight(40.0), straight(44.0), straight(60.0), straight(64.0)), ROUTE)
    assert {sup.kind for sup in planned.supports} == {rw.MAST} and len(planned.wires) == 4


@pytest.mark.parametrize("tags", [{"electrified": False}, {"railway": "tram"}, {"railway": "light_rail"}])
def test_only_an_electric_railway_has_them(tags):
    planned = rw.plan(doc(straight(40.0), **tags), ROUTE)
    assert not planned.supports and not planned.wires


def test_a_track_without_a_wire_still_keeps_the_masts_off_it():
    d = doc(straight(40.0), straight(44.0))
    d["lines"][1][0]["electrified"] = False
    planned = rw.plan(d, ROUTE)
    assert len(planned.wires) == 1 and np.abs(masts(planned)[:, 1] - 44.0).min() >= rw.TRACK_CLEAR_M


def test_none_on_a_bridge_but_the_wire_runs_across_a_short_one():
    d = {"lines": [[{"way_id": k, "xy": [[a, 40.0], [b, 40.0]], "railway": "rail", "bridge": bridge, "electrified": True}
                    for k, (a, b, bridge) in enumerate([(0, 210, False), (210, 240, True), (240, 600, False)])]], "meets": []}
    planned = rw.plan(d, ROUTE)
    x = masts(planned)[:, 0]
    assert not ((x > 210.0) & (x < 240.0)).any()
    assert len(planned.wires) == 1


def test_the_wires_stop_under_the_routes_bridge():
    planned = rw.plan(doc(straight(40.0)), ROUTE, blocked=shapely.box(290.0, 0.0, 310.0, 80.0))
    assert len(planned.wires) == 2
    assert not any(shapely.LineString(w).intersects(shapely.box(291.0, 0.0, 309.0, 80.0)) for w in planned.wires)


def test_nothing_comes_up_through_a_viaduct_over_the_tracks():
    deck = shapely.LineString([(150.0, 0.0), (450.0, 70.0)]).buffer(6.0, cap_style="flat")  # across them at a slant
    planned = rw.plan(doc(straight(36.0), straight(40.0), straight(44.0), straight(48.0)), ROUTE, blocked=deck)
    assert len(planned.supports) >= 6 and {sup.kind for sup in planned.supports} == {rw.PORTAL}
    for sup in planned.supports:
        assert shapely.distance(deck, shapely.LineString(sup.masts)) >= rw.DECK_CLEAR_M - 1e-6
    for wire in planned.wires:
        assert not shapely.intersects(deck, shapely.LineString(wire))
    # Beside a track that runs along under its edge, too: there the masts' own places were in the road.
    beside = shapely.box(0.0, 42.0, 600.0, 54.0)
    planned = rw.plan(doc(straight(40.0)), ROUTE, blocked=beside)
    assert (masts(planned)[:, 1] < 40.0).all() and len(planned.supports) == 13


def test_no_mast_stands_in_the_railways_own_deck_where_it_is_carried_on_past_the_mapped_bridge():
    """Dec 2026, Brisbane: a portal's mast came up from the bank through the edge of the next track's deck."""
    tracks = [straight(40.0), straight(44.0), straight(48.0)]
    deck = shapely.box(270.0, 45.5, 330.0, 50.5)  # the far track's: a mast beyond it would stand 3 m from the rails
    plain, planned = (rw.plan(doc(*tracks), ROUTE, own=own) for own in ((), [deck]))
    assert any(shapely.distance(deck, shapely.Point(p)) < rw.DECK_CLEAR_M for p in masts(plain))
    assert all(shapely.distance(deck, shapely.Point(p)) >= rw.DECK_CLEAR_M for p in masts(planned))
    assert len(planned.wires) == len(plain.wires) == 3  # they run on over it


def test_a_mast_stands_on_no_road_street_or_building():
    road = shapely.box(95.0, 20.0, 107.0, 60.0)
    street = SimpleNamespace(line=shapely.LineString([(200.0, 0.0), (200.0, 80.0)]), width_m=8.0, kind=streets.ROAD)
    house = shapely.box(290.0, 30.0, 310.0, 37.5)
    planned = rw.plan(doc(straight(40.0), straight(44.0)), ROUTE, road, [street], [house])
    p = [shapely.Point(q) for q in masts(planned)]
    assert not any(q.intersects(road) for q in p)
    assert min(q.distance(street.line) for q in p) >= 4.0 + rw.ROAD_CLEAR_M - 1e-6
    assert min(q.distance(house) for q in p) >= rw.WALL_CLEAR_M - 1e-6
    assert len(planned.wires) == 2  # moved along, so no gap


def test_on_a_bend_they_stand_closer():
    a = np.linspace(0.0, np.pi / 2, 60)
    bend = np.column_stack([300.0 * np.sin(a), 340.0 - 300.0 * np.cos(a)])
    planned = rw.plan(doc(bend), ROUTE)
    (wire,) = planned.wires
    line = shapely.LineString(bend)
    assert np.hypot(*np.diff(wire, axis=0).T).max() < rw.SPACING_M - 5.0
    assert max(line.distance(shapely.Point(p)) for p in shapely.get_coordinates(shapely.segmentize(shapely.LineString(wire), 2.0))) \
        <= rw.STRAY_M + 0.1


# -- the meshes ---------------------------------------------------------------------------------------------------------

def tops(built, what):
    p = np.vstack([m.positions for m in built.meshes if what in m.name])
    return p[:, 1].min(), p[:, 1].max()


def test_the_wires_hang_at_the_standard_height_over_the_rails():
    planned = rw.plan(doc(straight(40.0), straight(44.0)), ROUTE)
    built = rw.build(planned, FRAME, flat(12.0), flat(11.4), ROUTE)
    lo, hi = tops(built, "WIRES")
    assert lo == pytest.approx(12.0 + rw.CONTACT_M, abs=0.02) and hi == pytest.approx(12.0 + rw.CONTACT_M + rw.DEPTH_M, abs=0.02)
    lo, hi = tops(built, "POLES")
    assert lo == pytest.approx(11.4 - rw.MAST_SINK_M, abs=0.01)
    assert hi == pytest.approx(12.0 + rw.CONTACT_M + rw.DEPTH_M + rw.MAST_OVER_M, abs=0.05)
    assert built.stats == {"masts": 26, "portals": 0, "wire_m": 1200}
    assert set(built.materials()) == set(built.textures()) == {rw.WIRE_MATERIAL, rw.MAST_MATERIAL}
    assert all(m.name.startswith(rw.PREFIX) and m.lod_out_m for m in built.meshes)


def test_a_portals_beam_is_over_the_upper_wire():
    built = rw.build(rw.plan(doc(*(straight(40.0 + 4 * k) for k in range(4))), ROUTE), FRAME, flat(0.0), flat(0.0), ROUTE)
    assert built.stats["portals"] == 13
    assert tops(built, "POLES")[1] > rw.CONTACT_M + rw.DEPTH_M + sum(rw.BEAM_M) - 0.06


def test_a_line_that_isnt_drawn_has_no_wires():
    planned = rw.plan(doc(straight(40.0)), ROUTE)
    built = rw.build(planned, FRAME, flat(np.nan), flat(0.0), ROUTE)
    assert not built.meshes
    half = rw.build(planned, FRAME, lambda e, n: np.where(np.asarray(e) < 300.0, 0.0, np.nan), flat(0.0), ROUTE)
    assert 200 <= half.stats["wire_m"] <= 300


def test_over_a_level_crossing_the_height_comes_from_the_bed_beside_the_road():
    planned = rw.plan(doc(straight(40.0)), ROUTE)
    rails = lambda e, n: np.where(np.abs(np.asarray(e) - 300.0) < 6.0, np.nan, 3.0)  # noqa: E731
    built = rw.build(planned, FRAME, rails, flat(3.0), ROUTE)
    assert built.stats["wire_m"] == 600
    assert tops(built, "WIRES")[0] == pytest.approx(3.0 + rw.CONTACT_M, abs=0.02)


def test_droppers_are_only_drawn_near_the_road():
    near, far = (rw.build(rw.plan(doc(straight(y)), ROUTE), FRAME, flat(0.0), flat(0.0), ROUTE) for y in (40.0, 200.0))
    assert near.stats == far.stats
    count = [sum(len(m.triangles) for m in b.meshes if "WIRES" in m.name) for b in (near, far)]
    assert count[0] > 1.3 * count[1]


def test_nothing_without_railways():
    assert rw.plan(None, ROUTE).supports == [] and not rw.wired(None)
    assert not rw.build(rw.plan(None, ROUTE), FRAME, flat(0.0), flat(0.0), ROUTE).meshes


# -- the stage that builds them ------------------------------------------------------------------------------------------

class _Dem:
    resolution_m = 2.0

    def load_corridor(self, xy, m):
        return 1

    def sample(self, x, y):
        return np.full(np.broadcast(x, y).shape, 30.0)


class _Region:
    epsg = 28355
    grass = None
    speed_limits = None
    bridge_register = None
    bridge_register_attribution = None
    speed_limits_attributions = {}
    house = None

    def elevation(self, settings):
        return _Dem()

    def to_lonlat(self):
        from pyproj import Transformer

        return Transformer.from_crs(28355, 4326, always_xy=True)

    def streets(self, bbox, settings):
        return []

    def buildings(self, bbox, settings):
        if self.house is None:
            raise OSError("no answer")
        return [self.house]


def test_the_mesh_stage_builds_them_over_the_line_beside_the_road(tmp_path, monkeypatch):
    from mapcreator import config
    from mapcreator.core import railways
    from mapcreator.core.scene import Scene
    from mapcreator.job import Job, Waypoint
    from mapcreator.pipeline import mesh_stage, profile_stage, route_stage, section_stage
    from mapcreator.pipeline.workdir import WorkDir

    region = _Region()
    for stage in (profile_stage, section_stage, mesh_stage):
        monkeypatch.setattr(stage, "job_region", lambda waypoints: region)
    job = Job(track_id="t", waypoints=[Waypoint(lon=147.30, lat=-42.80), Waypoint(lon=147.31, lat=-42.80)])
    work = WorkDir(tmp_path / "work")
    x0, y0 = 520_000.0, 5_250_000.0
    xy = np.column_stack([x0 + np.arange(0, 401.0, 10.0), np.full(41, y0)])
    np.savez_compressed(work.stage(route_stage.STAGE) / "route.npz", xy=xy, seg_run=np.zeros(40, np.int64), epsg=28355)
    work.write_json(route_stage.STAGE, "runs.json", [{"from_m": 0.0, "to_m": 400.0, "way_id": 1,
                                                     "tags": {"highway": "secondary", "surface": "asphalt", "width": "8"}}])
    tracks = doc([(x0, y0 + 40), (x0 + 400, y0 + 40)], [(x0, y0 + 44), (x0 + 400, y0 + 44)], nodes=[], gauge_m=1.067,
                 tunnel=False)
    work.write_json(route_stage.STAGE, railways.FILE, {"version": 1, "crossings": [], **tracks})
    profile_stage.run(job, config.load(), work)
    section_stage.run(job, config.load(), work)

    assert "rail_wires" not in mesh_stage.run(job, config.load(), work)  # the buildings can't be read: none

    region.house = shapely.box(x0 + 90, y0 + 30, x0 + 110, y0 + 37.5)
    built = mesh_stage.run(job, config.load(), work)["rail_wires"]
    assert built["portals"] == 0 and built["masts"] >= 14 and built["wire_m"] == pytest.approx(800, abs=60)
    scene = Scene.load(work.root / mesh_stage.STAGE)
    mine = [m for m in scene.meshes if m.name.startswith(rw.PREFIX)]
    assert {m.material for m in mine} == {rw.WIRE_MATERIAL, rw.MAST_MATERIAL} <= set(scene.materials)
    bed = np.concatenate([m.positions for m in scene.meshes if m.name.startswith(railways.TRACK_PREFIX)])
    wire = np.concatenate([m.positions for m in mine if m.material == rw.WIRE_MATERIAL])
    assert wire[:, 1].min() - bed[:, 1].max() == pytest.approx(rw.CONTACT_M, abs=0.3)
