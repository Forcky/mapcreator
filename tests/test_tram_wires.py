"""The overhead wires and poles along tram tracks (`core.tram_wires`): which tracks have them, where the supports stand, what
the poles keep off, how the wire follows a bend and stops at a bridge, and the meshes on the finished ground."""

from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from mapcreator.core import streets, tram_wires as tw
from mapcreator.core.scene import LocalFrame

FRAME = LocalFrame(0.0, 0.0, 0.0)
S = np.arange(0.0, 601.0, 2.0)
ROUTE = np.column_stack([S, np.zeros(len(S))])  # due east
EAST = np.zeros(len(S))
HALF = np.full(len(S), 6.0)


def doc(*tracks, **tags):
    return {"lines": [[{"way_id": k + 1, "xy": [list(p) for p in xy], "railway": "tram", "bridge": False, "electrified": True,
                        **tags}] for k, xy in enumerate(tracks)], "meets": []}


def straight(y, x0=0.0, x1=600.0):
    return [(x0, y), (x1, y)]


def plan(d, **kw):
    kw.setdefault("half_l", HALF)
    kw.setdefault("half_r", HALF)
    return tw.plan(d, S, ROUTE, EAST, **kw)


def kerbed(on=1.0):
    return SimpleNamespace(k={"L": np.full(len(S), on), "R": np.full(len(S), on)})


def poles(supports):
    return np.array([p for q in supports for p in q.poles])


def flat(e, n):
    return np.zeros(np.shape(e))


# -- where they stand ---------------------------------------------------------------------------------------------------

def test_a_street_has_span_wires_from_kerb_to_kerb():
    supports, wires = plan(doc(straight(1.7), straight(-1.7)), kerbs=kerbed())
    assert {p.kind for p in supports} == {tw.SPAN} and len(supports) == 21
    p = poles(supports)
    assert np.unique(np.round(p[:, 1], 2)).tolist() == [-6.95, 6.95]  # 0.5 m behind either kerb's face
    assert all(len(q.holds) == 2 for q in supports)  # one span wire holds both tracks' wires
    assert np.allclose(np.diff(np.unique(p[:, 0].round(1))), tw.SPACING_M)
    assert len(wires) == 2 and all(np.ptp(w[:, 0]) == pytest.approx(600.0) for w in wires)


def test_with_no_kerb_the_poles_stand_further_back():
    supports, _ = plan(doc(straight(1.7), straight(-1.7)))
    assert np.abs(poles(supports)[:, 1]) == pytest.approx(6.0 + tw.VERGE_BACK_M)


@pytest.mark.parametrize("tags", [{"electrified": False}, {"railway": "rail"}, {"bridge": True}])
def test_only_a_tram_line_with_a_wire_on_the_ground_has_them(tags):
    assert plan(doc(straight(1.7), **tags)) == ([], [])


def test_a_light_rail_track_counts_as_a_trams():
    assert plan(doc(straight(1.7), railway="light_rail"))[0]
    assert tw.wired(doc(straight(1.7), railway="light_rail")) and not tw.wired(doc(straight(1.7), railway="rail"))


def test_on_their_own_ground_the_poles_stand_between_the_tracks():
    supports, _ = plan(doc(straight(20.0), straight(23.6)))
    assert {p.kind for p in supports} == {tw.CENTRE}
    assert poles(supports)[:, 1] == pytest.approx(21.8, abs=0.05)
    assert all(len(p.holds) == 2 for p in supports)


def test_tracks_too_close_for_a_pole_between_them_have_one_either_side():
    supports, _ = plan(doc(straight(20.0), straight(23.0)))
    assert {p.kind for p in supports} == {tw.SPAN}
    assert np.unique(poles(supports)[:, 1].round(1)).tolist() == [17.8, 25.2]


def test_a_single_track_has_poles_beside_it():
    supports, _ = plan(doc(straight(20.0)))
    assert {p.kind for p in supports} == {tw.SIDE}
    assert np.abs(poles(supports)[:, 1] - 20.0) == pytest.approx(tw.BESIDE_TRACK_M, abs=0.05)


def test_a_street_thats_only_mapped_has_its_own():
    road = streets.Street(shapely.LineString([(0, 60), (600, 60)]), 10.0, streets.ROAD)
    supports, _ = plan(doc(straight(58.3), straight(61.7)), streets=[road])
    assert {p.kind for p in supports} == {tw.SPAN}
    assert np.unique(poles(supports)[:, 1].round(1)).tolist() == [54.2, 65.8]


# -- what they keep off -------------------------------------------------------------------------------------------------

def test_a_pole_stands_in_no_side_road_building_or_kept_ground():
    side = streets.Street(shapely.LineString([(150, 0), (150, 40)]), 8.0, streets.ROAD)
    house = shapely.box(264, 6.5, 276, 15)
    stop = shapely.box(385, -9, 395, -6)
    supports, wires = plan(doc(straight(1.7), straight(-1.7)), kerbs=kerbed(), streets=[side], buildings=[house], keep_out=stop)
    p = poles(supports)
    for shape in (side.line.buffer(4.0 + 0.2, cap_style="flat"), house.buffer(tw.WALL_CLEAR_M - 0.01), stop):
        assert not shapely.intersects_xy(shape, p[:, 0], p[:, 1]).any()
    assert len(wires) == 2 and all(np.ptp(w[:, 0]) > 570.0 for w in wires)  # moved along, and the wires run on
    assert max(np.diff(w[:, 0]).max() for w in wires) <= tw.MAX_GAP_M


def test_none_stand_where_a_side_road_opens():
    clear = {k: (S < 140) | (S > 160) for k in "LR"}
    supports, _ = plan(doc(straight(1.7), straight(-1.7)), clear=clear)
    x = poles(supports)[:, 0]
    assert not ((x > 141) & (x < 159)).any()


def test_the_wires_stop_at_a_bridge():
    supports, wires = plan(doc(straight(1.7), straight(-1.7)), kerbs=kerbed(), blocked=shapely.box(200, -20, 300, 20))
    x = np.concatenate([poles(supports)[:, 0], *(w[:, 0] for w in wires)])
    assert not ((x > 201) & (x < 299)).any()
    assert len(wires) == 4


def test_no_span_wire_crosses_a_bridge_between_the_tracks():
    supports, wires = plan(doc(straight(1.7), straight(-1.7)), kerbs=kerbed(), blocked=shapely.box(200, -0.5, 300, 0.5))
    held = np.array([q for sup in supports for q in sup.holds])[:, 0]
    assert len(supports) > 6 and not ((held > 200) & (held < 300)).any()


# -- bends --------------------------------------------------------------------------------------------------------------

def test_on_a_bend_the_supports_stand_closer_so_the_wire_stays_over_the_track():
    r, a = 40.0, np.linspace(0.0, np.pi / 2, 60)
    bend = np.column_stack([300.0 + r * np.sin(a), 60.0 - r * np.cos(a)])
    track = np.vstack([[(100.0, 20.0)], bend, [(340.0, 110.0)]])
    _, wires = plan(doc(track))
    line = shapely.LineString(track)
    assert len(wires) == 1
    off = shapely.distance(line, shapely.points(shapely.get_coordinates(shapely.segmentize(shapely.LineString(wires[0]), 1.0))))
    assert off.max() < 1.0 and np.median(off) < 0.3
    assert np.hypot(*np.diff(wires[0], axis=0).T).min() < 15.0


# -- the plan as saved, and the meshes ----------------------------------------------------------------------------------

def test_the_wires_hang_over_the_road_at_the_standard_height():
    d = tw.record(*plan(doc(straight(1.7), straight(-1.7)), kerbs=kerbed()))
    built = tw.build(d, FRAME, flat)
    assert built.stats["poles"] == 42 and built.stats["wire_m"] == 1200
    by = {}
    for m in built.meshes:
        assert m.renderable and m.name.startswith("TRAMWIRE_")
        by.setdefault(m.material, []).append(np.asarray(m.positions))
    wire, pole = (np.concatenate(by[k]) for k in (tw.WIRE_MATERIAL, tw.POLE_MATERIAL))
    assert 5.4 < wire[:, 1].min() < tw.CONTACT_M < wire[:, 1].max() < 6.3  # the span wire rises 1 in 10 to its poles
    assert pole[:, 1].min() == pytest.approx(-tw.POLE_SINK_M) and pole[:, 1].max() == pytest.approx(tw.POLE_M)
    assert np.abs(pole[:, 2]).min() > 6.5  # nothing but wire over the road
    assert set(built.materials()) == set(built.textures()) == {tw.WIRE_MATERIAL, tw.POLE_MATERIAL}


def test_a_pole_with_arms_reaches_out_over_each_track():
    d = tw.record(*plan(doc(straight(20.0), straight(23.6))))
    pole = np.concatenate([np.asarray(m.positions) for m in tw.build(d, FRAME, flat).meshes if m.material == tw.POLE_MATERIAL])
    arm = np.abs(pole[(pole[:, 1] > 5.9) & (pole[:, 1] < 6.2)][:, 2])
    assert arm.min() < 20.0 and arm.max() > 23.6


def test_they_follow_the_ground_and_stop_where_it_ends():
    d = tw.record(*plan(doc(straight(1.7), straight(-1.7)), kerbs=kerbed()))
    built = tw.build(d, FRAME, lambda e, n: np.where(np.asarray(e) > 300.0, np.nan, 0.05 * np.asarray(e)))
    p = np.concatenate([np.asarray(m.positions) for m in built.meshes])
    assert p[:, 0].max() < 301.0 and p[:, 1].max() > 15.0 + tw.CONTACT_M
    assert tw.build(None, FRAME, flat).meshes == []


def test_no_tree_stands_at_a_pole():
    d = tw.record(*plan(doc(straight(1.7), straight(-1.7)), kerbs=kerbed()))
    zone = tw.zone(d)
    assert shapely.contains_xy(zone, 30.0, 7.5) and not shapely.contains_xy(zone, 45.0, 7.5)
    assert tw.zone(None) is None


# -- the stages that use them -------------------------------------------------------------------------------------------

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


def test_the_stages_plan_them_and_build_them_on_the_road_as_drawn(tmp_path, monkeypatch):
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
                                                     "tags": {"highway": "secondary", "surface": "asphalt", "width": "12"}}])
    tracks = doc([(x0, y0 + 1.7), (x0 + 400, y0 + 1.7)], [(x0, y0 - 1.7), (x0 + 400, y0 - 1.7)])
    for pieces in tracks["lines"]:
        pieces[0] |= {"nodes": [], "gauge_m": 1.435, "tunnel": False, "way_id": pieces[0]["way_id"]}
    work.write_json(route_stage.STAGE, railways.FILE, {"version": 1, "crossings": [], **tracks})
    profile_stage.run(job, config.load(), work)

    assert "tram_wires" not in section_stage.run(job, config.load(), work)  # the buildings can't be read: none
    assert section_stage.tram_poles(work) is None

    region.house = shapely.box(x0 + 80, y0 + 6.5, x0 + 95, y0 + 15)
    out = section_stage.run(job, config.load(), work)
    planned = section_stage.tram_poles(work)
    assert out["tram_wires"][tw.SPAN] >= 12 and out["tram_wires"]["wire_m"] == pytest.approx(800, abs=30)
    p = np.array([q for sup in planned["supports"] for q in sup["poles"]])
    assert not shapely.intersects_xy(region.house, p[:, 0], p[:, 1]).any()

    built = mesh_stage.run(job, config.load(), work)
    assert built["tram_wires"]["poles"] == len(p)
    scene = Scene.load(work.root / mesh_stage.STAGE)
    mine = [m for m in scene.meshes if m.name.startswith(tw.PREFIX)]
    assert {m.material for m in mine} == {tw.WIRE_MATERIAL, tw.POLE_MATERIAL} <= set(scene.materials)
    wire = np.concatenate([m.positions for m in mine if m.material == tw.WIRE_MATERIAL])
    assert scene.frame.h0 + wire[:, 1].min() == pytest.approx(30.0 + tw.CONTACT_M, abs=0.3)


def test_the_bridges_over_the_route_that_no_wire_may_cross(tmp_path):
    from mapcreator.pipeline import route_stage, section_stage
    from mapcreator.pipeline.workdir import WorkDir

    work = WorkDir(tmp_path)
    assert section_stage.decks_over(work) == []
    lines = [{"relation": "over", "kind": kind, "structure": {"deck": [[x, -20.0], [x, 20.0]]}}
             for kind, x in (("path", 100.0), ("railway", 200.0))]
    lines += [{"relation": "under", "kind": "path", "structure": None}, {"relation": "over", "kind": "path", "structure": None}]
    work.write_json(route_stage.STAGE, "crossing_lines.json", {"version": 1, "crossings": lines})
    work.write_json(section_stage.STAGE, section_stage.CROSSING_ROADS,
                    {"roads": [], "decks": [{"outline": [[290, -9], [310, -9], [310, 9], [290, 9]]}]})
    assert [g.centroid.x for g in section_stage.decks_over(work)] == [300.0, 100.0, 200.0]
    assert [g.centroid.x for g in section_stage.decks_over(work, railways=False)] == [300.0, 100.0]
