"""A road authority's survey beside the route (`core.road_survey`): matching its stretches and mapped barriers to the
stations, where the barriers' ends go, how wide the lanes are, the mirror, and Victoria's survey."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from mapcreator.core import road_survey as rs
from mapcreator.core import roadside, section
from mapcreator.core.road_survey import CONCRETE, END, NONE, RAIL, WIRE, Barrier, Side, Stretch, Survey
from mapcreator.core.scene import LocalFrame
from mapcreator.pipeline import section_stage
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.providers import road_survey as mirror
from mapcreator.providers.nsw import road_widths as nsw
from mapcreator.providers.vic import road_survey as vic
from mapcreator.providers.wa import road_survey as wa
from mapcreator.regions import australia

HALF = 3.5
N = 601


def straight(n=N):
    s = np.arange(n, dtype=float)
    return s, np.column_stack([s, np.zeros(n)]), np.zeros(n)


def along(survey, road=None):
    s, xy, h = road or straight()
    half = np.full(len(s), HALF)
    return rs.project(s, xy, h, half, half, survey)


def row(x0, x1, left=NONE, right=NONE, y=0.0, **kw):
    def side(b):
        return Side(b, (1.0, 5.0) if b not in (None, NONE) else None, (0.0, 0.0))

    return Stretch(shapely.LineString([(x0, y), (x1, y)]), side(left), side(right), **{"length_m": abs(x1 - x0), **kw})


def slopes(**on):
    out = {"L": np.zeros(N, bool), "R": np.zeros(N, bool)}
    for k, spans in on.items():
        for a, b in spans:
            out[k][a:b + 1] = True
    return out


def spans(mask):
    return rs._runs(mask)


def test_a_stretch_covers_its_stations_and_its_sides_turn_with_its_direction():
    a = along(Survey([row(100, 200, left=RAIL), row(400, 300, left=WIRE)]))
    assert spans(a.barrier["L"] == rs.CODES[RAIL]) == [(100, 200)]
    assert spans(a.barrier["R"] == rs.CODES[WIRE]) == [(300, 400)]  # drawn against the route: its left is our right
    assert (a.barrier["L"][:100] == rs.UNKNOWN).all() and a.sources == {""}


def test_a_chord_across_a_bend_matches_and_a_road_crossing_the_route_does_not():
    r, n = 60.0, 95  # 94 m round a 60 m bend: the chord's middle is 17 m off the road
    s = np.arange(n, dtype=float)
    t = s / r
    xy = np.column_stack([r * np.sin(t), r * (1 - np.cos(t))])
    st = Stretch(shapely.LineString([xy[2], xy[92]]), Side(RAIL, (1, 5)), length_m=90.0)
    a = along(Survey([st]), (s, xy, t))
    assert (a.barrier["L"][2:93] == rs.CODES[RAIL]).all()
    crossing = Stretch(shapely.LineString([(300, -50), (300, 50)]), Side(RAIL, (1, 5)), length_m=100.0)
    leaving = Stretch(shapely.LineString([(300, 0), (300, 100)]), Side(RAIL, (1, 5)), length_m=100.0)
    assert not along(Survey([crossing, leaving])).sources


def test_a_stretch_over_the_route_s_start_covers_what_is_on_it():
    a = along(Survey([row(-40, 60, left=RAIL)]))
    assert spans(a.barrier["L"] == rs.CODES[RAIL]) == [(0, 60)]


def test_a_divided_road_s_other_carriageway_is_not_the_route_s():
    a = along(Survey([row(100, 200, left=RAIL, y=-12.0, one_way=True), row(200, 100, left=WIRE, y=1.0, one_way=True)]))
    assert (a.barrier["L"][100:201] == rs.CODES[RAIL]).all() and (a.barrier["R"][100:201] == rs.CODES[NONE]).all()


def test_stretches_whose_position_wandered_are_placed_by_their_distance_along_the_road():
    def road(gap=0.0, off=60.0):
        near = [row(0, 100, left=NONE), row(400, 500, left=NONE)]
        lost = [row(110, 190, left=RAIL, y=off), row(290, 210, left=WIRE, y=-off), row(300, 390, left=RAIL, y=off)]
        at = [1000.0, 1400.0 + gap, 1100.0, 1200.0, 1300.0]
        return Survey([replace(st, road="A", at_m=m, length_m=100.0) for st, m in zip(near + lost, at)])

    left = along(road()).barrier["L"]
    assert (left[105:195] == rs.CODES[RAIL]).all() and (left[205:295] == rs.CODES[WIRE]).all()
    assert (left[305:395] == rs.CODES[RAIL]).all() and (left[405:495] == rs.CODES[NONE]).all()
    for other in (road(gap=300.0), road(off=200.0)):  # the route went another way, or the survey was somewhere else
        assert (along(other).barrier["L"][105:395] == rs.UNKNOWN).all()


def test_past_the_last_matched_stretch_the_distance_holds_to_the_route_s_end_or_not_at_all():
    def road(offs):
        y = [0.0, 0.0, *offs]
        return Survey([replace(row(100 * k + 1, 100 * k + 99, left=RAIL, y=y[k]), road="A", at_m=100.0 * k, length_m=100.0)
                       for k in range(len(y))])

    assert (along(road([40, 60, 80, 60])).barrier["L"][205:] == rs.CODES[RAIL]).all()
    assert (along(road([40, 80, 200, 320])).barrier["L"][205:] == rs.UNKNOWN).all()  # it left the road
    assert (along(road([40, 60])).barrier["L"][205:] == rs.UNKNOWN).all()  # the road ended first


def test_the_slope_places_a_barrier_s_ends_within_its_last_100_m():
    a = along(Survey([row(100, 200, left=RAIL), row(200, 300, left=RAIL), row(300, 400)]))
    masks, kinds, stats = rs.rails(np.arange(N, dtype=float), a, slopes(L=[(140, 260), (320, 350)]))
    assert spans(masks["L"]) == [(140, 260)]  # not the slope's own rail where the survey has none
    assert stats["L"]["none_there_m"] == 31.0 and stats["L"]["coded_m"] == 121.0


def test_a_barrier_with_level_ground_beside_it_runs_its_whole_stretch():
    a = along(Survey([row(100, 200, right=CONCRETE), row(200, 300, right=END)]))
    masks, kinds, _ = rs.rails(np.arange(N, dtype=float), a, slopes())
    assert spans(masks["R"]) == [(100, 250)]  # and half way into the stretch it ends in
    assert (kinds["R"][100:251] == rs.CODES[CONCRETE]).all() and not masks["L"].any()


def test_the_slope_alone_decides_where_nothing_was_surveyed():
    a = along(Survey([row(100, 200)]))
    masks, _, stats = rs.rails(np.arange(N, dtype=float), a, slopes(L=[(50, 150), (300, 400)]))
    assert spans(masks["L"]) == [(50, 99), (300, 400)]


def test_a_barrier_ten_metres_out_or_more_is_not_drawn():
    st = Stretch(shapely.LineString([(100, 0), (200, 0)]), Side(RAIL, (10.0, 99.0)), Side(NONE))
    masks, _, _ = rs.rails(np.arange(N, dtype=float), along(Survey([st])), slopes(L=[(100, 200)]))
    assert not masks["L"].any()


def test_a_mapped_barrier_stands_where_it_is_mapped():
    bar = Barrier(shapely.LineString([(120, 6.0), (180, 6.0)]), WIRE)
    far = Barrier(shapely.LineString([(300, 40.0), (400, 40.0)]))
    across = Barrier(shapely.LineString([(500, 4.0), (500, 12.0)]))
    a = along(Survey([row(100, 200, left=NONE)], [bar, far, across]))
    masks, kinds, stats = rs.rails(np.arange(N, dtype=float), a, slopes(L=[(100, 200)]))
    assert spans(masks["L"]) == [(120, 180)] and kinds["L"][150] == rs.CODES[WIRE] and not masks["R"].any()
    half = {k: np.full(N, HALF) for k in "LR"}
    assert rs.beyond_edge(np.arange(N, dtype=float), a, half)["L"][150] == pytest.approx(2.5)


def test_a_barrier_seen_inside_the_road_stays_on_its_own_side():
    """Where OSM's line is metres off, a right-hand rail can cross it for a while: it's still the right-hand rail."""
    right = Barrier(shapely.LineString([(100, -2.0), (140, 0.5), (150, 0.5), (200, -3.0)]))
    left = Barrier(shapely.LineString([(100, 8.0), (200, 8.0)]))
    a = along(Survey([], [right, left]))
    masks, _, _ = rs.rails(np.arange(N, dtype=float), a, slopes())
    assert spans(masks["L"]) == spans(masks["R"]) == [(100, 200)]
    beyond = rs.beyond_edge(np.arange(N, dtype=float), a, {k: np.full(N, HALF) for k in "LR"})
    assert np.allclose(beyond["L"][100:201], 8.0 - HALF) and np.allclose(beyond["R"][100:201], 0.3)


def test_a_barrier_that_doubles_back_is_the_nearer_of_its_two_sides():
    loop = Barrier(shapely.LineString([(100, 5.0), (200, 6.0), (203, 9.0), (200, 12.0), (100, 12.0)]))
    a = along(Survey([], [loop]))
    assert np.allclose(a.mapped["L"][100:198], np.linspace(5.0, 6.0, 101)[:98], atol=0.05)


def test_two_barriers_that_overlap_are_not_joined_across():
    near, far = (Barrier(shapely.LineString([(a, y), (b, y)])) for a, b, y in ((100, 200, 5.0), (150, 300, 9.0)))
    a = along(Survey([], [near, far]))
    masks, _, _ = rs.rails(np.arange(N, dtype=float), a, slopes())
    assert spans(masks["L"]) == [(100, 200), (202, 300)]
    flared = along(Survey([], [Barrier(shapely.LineString([(100, 5.0), (120, 9.0), (300, 9.0)]))]))
    assert spans(rs.rails(np.arange(N, dtype=float), flared, slopes())[0]["L"]) == [(100, 300)]


def test_where_every_barrier_is_mapped_a_road_without_one_has_none():
    a = along(Survey(complete={"X": shapely.box(-10, -50, 300, 50)}))
    masks, _, _ = rs.rails(np.arange(N, dtype=float), a, slopes(L=[(100, 200), (400, 500)]))
    assert spans(masks["L"]) == [(400, 500)] and a.sources == {"X"}


def test_a_coded_barrier_stands_inside_its_band_and_behind_the_shoulder():
    s = np.arange(N, dtype=float)
    half = {k: np.full(N, HALF) for k in "LR"}

    def at(band, shoulder):
        st = Stretch(shapely.LineString([(0, 0), (100, 0)]), Side(RAIL, band, shoulder), length_m=100.0)
        return rs.beyond_edge(s, along(Survey([st])), half)["L"][50]

    assert at((0.0, 1.0), (0.0, 0.0)) == pytest.approx(0.8)
    assert at((1.0, 5.0), (0.0, 0.0)) == pytest.approx(1.0)
    assert at((1.0, 5.0), (2.4, 2.4)) == pytest.approx(3.0)
    assert at((5.0, 10.0), (0.0, 0.0)) == pytest.approx(5.0)
    assert np.isnan(rs.beyond_edge(s, along(Survey([row(0, 100)])), half)["L"][50])


def test_a_barrier_bends_in_round_uneven_ground_and_never_jumps():
    s = np.arange(N, dtype=float)
    rows = np.arange(100, 401)
    bank = (s >= 200) & (s <= 230)

    def rise(at, d):  # a bank 2 m high from 2.5 m out, on one stretch
        return np.where(bank[at] & (d > 2.5), 2.0, -0.06 * d)

    want = np.full(len(rows), 5.0)
    off = rs.on_level(s, rows, want, np.zeros(len(rows), bool), rise)
    assert (off[100:131] <= 2.5).all() and off[0] == off[-1] == 5.0
    assert np.abs(np.diff(off)).max() < 0.25
    assert (rs.on_level(s, rows, want, np.ones(len(rows), bool), rise) == 5.0).all()  # one mapped stays


def test_a_barrier_stands_before_a_bank_and_not_in_its_foot():
    s = np.arange(N, dtype=float)
    rows = np.arange(100, 401)

    def rise(at, d):  # a cutting's side from 2 m out, a metre up for each metre
        return np.where(d > 2.0, d - 2.0 - 0.12, -0.06 * d)

    off = rs.on_level(s, rows, np.full(len(rows), 2.3), np.zeros(len(rows), bool), rise)
    assert (off + rs.BACK_M <= 2.0 + 0.12 + rs.BANK_M + 1e-6).all() and (off >= rs.STANDARD_M).all()


def test_a_barrier_comes_in_to_meet_a_bridge_s_parapet():
    s = np.arange(N, dtype=float)
    fixed = (s >= 200) & (s <= 250)
    off = rs.towards(s, np.full(N, 2.3), fixed)
    assert off[200] == off[250] == 1.0 and off[195] == pytest.approx(1.5) and off[180] == off[270] == 2.3
    assert (rs.towards(s, np.full(N, 2.3), np.zeros(N, bool)) == 2.3).all()


def test_a_lane_is_brought_into_its_band_and_no_further():
    st = [row(0, 100, lane_m=(2.75, 3.25)), row(100, 200, lane_m=(0.0, 2.75)), row(200, 300, lane_m=(3.3, 3.3))]
    f = rs.lane_factor(along(Survey(st)), np.full(N, 3.4))
    assert f[50] * 3.4 == pytest.approx(3.25) and f[150] * 3.4 == pytest.approx(2.75)
    assert f[250] * 3.4 == pytest.approx(3.3) and f[400] == 1.0
    assert rs.lane_factor(along(Survey(st)), np.full(N, np.nan)).tolist() == [1.0] * N


def test_only_our_own_lane_widths_give_way_to_a_survey():
    def lane(tags, unsealed=False):
        return section.lane_width(tags, section.width_from_tags(tags, unsealed)[1], unsealed)

    assert lane({"highway": "primary"}) == 3.4 and lane({"highway": "secondary", "lanes": "3"}) == 3.2
    for tags in ({"highway": "primary", "width": "7"}, {"highway": "track"}, {"highway": "tertiary", "narrow": "yes"}):
        assert np.isnan(lane(tags)), tags
    assert np.isnan(lane({"highway": "primary"}, unsealed=True))


def test_concrete_and_wire_are_drawn_as_themselves_and_every_kind_stops_a_car():
    s, xy, h = straight(101)
    half, flat = np.full(101, HALF), np.zeros(101)
    kind = np.where(s < 30, rs.CODES[RAIL], np.where(s < 60, rs.CODES[CONCRETE], rs.CODES[WIRE]))
    masks = {"L": (s >= 10) & (s <= 90), "R": np.zeros(101, bool)}
    meshes, stats = roadside.guard_rails(s, xy, flat, h, half, half, flat, flat, None, LocalFrame(0.0, 0.0, 0.0),
                                         masks=masks, kinds={"L": kind, "R": kind})
    drawn = [m for m in meshes if m.name.startswith("RAIL_")]
    assert [m.material for m in drawn] == ["rail", roadside.CONCRETE_MATERIAL, "rail"]
    assert sum(m.name.startswith("1WALL_RAIL_") for m in meshes) == 3 and stats["L"]["metres"] == 81.0
    # The pieces meet end to end.
    ends = [(m.positions[:, 0].min(), m.positions[:, 0].max()) for m in drawn]
    assert ends[0][1] == pytest.approx(ends[1][0], abs=0.1) and ends[1][1] == pytest.approx(ends[2][0], abs=0.1)
    c = drawn[1]
    tri = c.positions[c.triangles]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    assert (np.einsum("ij,ij->i", normal, c.normals[c.triangles[:, 0]]) > 0).all()
    # The face towards the road (which is on the barrier's right, -y, AC's +z) looks at it.
    side = np.abs(c.normals[:, 2]) > 0.5
    middle = c.positions[side][:, 2].mean()
    assert (np.sign(c.normals[side][:, 2]) == np.sign(c.positions[side][:, 2] - middle)).all()


def test_the_survey_comes_back_from_its_files(tmp_path):
    a = along(Survey([row(100, 200, left=RAIL, lane_m=(2.75, 3.25), source="VICTORIA")]))
    np.savez_compressed(tmp_path / "a.npz", **a.arrays())
    with np.load(tmp_path / "a.npz") as f:
        b = rs.Along.from_arrays(f)
    assert b.sources == {"VICTORIA"} and (b.barrier["L"] == a.barrier["L"]).all()
    np.testing.assert_array_equal(b.lane[0], a.lane[0])

    st = Stretch(shapely.LineString([(145.0, -37.0), (145.001, -37.0)]), Side(RAIL, (1.0, 5.0), (0.0, 1.0)), Side(None),
                 (2.75, 3.25), True, 100.0, road="A 1", at_m=1200.0)
    bar = Barrier(shapely.LineString([(145.0, -37.0), (145.001, -37.0)]), CONCRETE)
    path = tmp_path / "m.sqlite"
    assert mirror.write_mirror(path, Survey([st], [bar], {"": shapely.box(144, -38, 146, -36)}), {}, epsg=4326) == 2
    got = mirror.read(path, (144.9, -37.1, 145.1, -36.9), 4326, "S")
    assert got.stretches == [Stretch(st.line, st.left, st.right, st.lane_m, True, 100.0, "S", "A 1", 1200.0)]
    assert got.barriers == [Barrier(bar.line, CONCRETE, "S")] and list(got.complete) == ["S"]
    assert not mirror.read(path, (140.0, -37.1, 140.1, -36.9), 4326).stretches
    assert len(got.merged(got).stretches) == 1


HEADER = ["Road name", "Distance", "Carriageway", "Length", "Latitude", "Longitude", "End Latitude", "End Longitude", "Lane width",
          "Roadside severity - driver-side distance", "Roadside severity - driver-side object",
          "Roadside severity - passenger-side distance", "Roadside severity - passenger-side object",
          "Paved shoulder - driver-side", "Paved shoulder - passenger-side"]


def test_victoria_s_codes():
    line = "A Road,1.25,3,0.1,-37.0,145.0,-37.0,145.001,2,3,4,2,1,4,2"
    st = vic.stretch(next(vic.rows([",".join(HEADER), line])))
    assert st.left == Side(RAIL, (1.0, 5.0), (1.0, 2.4)) and st.right == Side(WIRE, (5.0, 10.0), (0.0, 0.0))
    assert st.lane_m == (2.75, 3.25) and not st.one_way and st.length_m == pytest.approx(100.0)
    tree = vic.stretch(next(vic.rows([",".join(HEADER), line.replace(",2,1,4,2", ",2,11,4,2").replace(",3,0.1", ",1,0.1")])))
    assert tree.left.barrier == NONE and tree.one_way
    assert (st.road, st.at_m) == ("A Road 3", 1250.0)
    assert vic.stretch(next(vic.rows([",".join(HEADER), line.replace("145.001", "145.0")]))) is None  # no length
    with pytest.raises(ValueError, match="lanewidth"):
        list(vic.rows([",".join(h for h in HEADER if h != "Lane width"), line]))


def test_victoria_s_file_is_found_in_the_portal_s_record():
    record = {"result": {"resources": [{"format": "PDF", "url": "a"}, {"format": "csv", "url": "b"}]}}
    assert vic.csv_url(record) == "b"
    with pytest.raises(ValueError):
        vic.csv_url({"result": {"resources": []}})


def wa_length(**over):
    p = {"CWY": "Single", "NO_OF_LANES": 2, "TRAFFICABLE_SURF_WIDTH": 7.0, "UNSEALED": "No", "SHOULDER_SEALED_L": "Yes",
         "SEALED_SHOULDER_L": 1.5, "SHOULDER_SEALED_R": "No", "SEALED_SHOULDER_R": None,
         "KERB_L": "No", "KERB_R": "Yes"}
    return {"properties": p | over, "geometry": {"type": "LineString", "coordinates": [[116.0, -32.0], [116.001, -32.0]]}}


def test_western_australia_s_lanes_are_its_measured_width_over_its_own_count():
    st = wa.stretch(wa_length())
    assert st.lane_m == (3.5, 3.5) and not st.one_way
    assert st.left == Side(None, None, (1.5, 1.5), False) and st.right == Side(None, None, (0.0, 0.0), True)
    assert wa.stretch(wa_length(TRAFFICABLE_SURF_WIDTH=12.4)).lane_m is None  # not one lane's width
    assert wa.stretch(wa_length(NO_OF_LANES=None)).lane_m is None
    assert wa.stretch(wa_length(SEALED_SHOULDER_L=9.0)).left.shoulder_m is None
    assert wa.stretch(wa_length(UNSEALED="Yes")) is None
    assert wa.stretch({"properties": {}, "geometry": None}) is None


def test_western_australia_s_right_carriageway_runs_with_its_traffic():
    left, right = wa.stretch(wa_length(CWY="Left")), wa.stretch(wa_length(CWY="Right"))
    assert left.one_way and right.one_way
    assert list(right.line.coords) == list(left.line.coords)[::-1]
    assert (right.left, right.right) == (left.right, left.left)


def test_western_australia_s_widths_reach_the_road_and_leave_its_barriers_to_the_slope(tmp_path):
    region = australia(50)
    e, n = region.to_xy().transform(116.2, -31.9)
    to = region.to_lonlat()
    s, xy, h = straight()
    xy = xy + (e, n)
    f = wa_length(TRAFFICABLE_SURF_WIDTH=6.2)
    f["geometry"]["coordinates"] = [to.transform(*xy[100]), to.transform(*xy[200])]
    path = tmp_path / "wa.sqlite"
    assert wa.write_mirror(path, [wa.stretch(f)], {}) == 1
    got, credits = section_stage._road_survey(SimpleNamespace(wa_road_survey=str(path)), region, WorkDir(tmp_path),
                                              {"s": s, "xy": xy, "heading": h}, np.full(N, HALF))
    assert credits == [wa.ATTRIBUTION] and got.sources == {"WESTERN_AUSTRALIA"}
    np.testing.assert_allclose(got.lane[0][105:195], 3.1, atol=1e-5)
    np.testing.assert_allclose(got.lane[1][105:195], 3.1, atol=1e-5)
    assert (got.barrier["L"] == rs.UNKNOWN).all() and (got.barrier["R"] == rs.UNKNOWN).all()
    assert (got.kerb["L"][105:195] == 0).all() and (got.kerb["R"][105:195] == 1).all() and np.isnan(got.kerb["R"][300])
    assert rs.notes(got) == [rs.MEASURED_NOTE]


def _stage(tmp_path, region, settings):
    s, xy, h = straight()
    return section_stage._road_survey(settings, region, WorkDir(tmp_path), {"s": s, "xy": xy, "heading": h},
                                      np.full(N, HALF))


def test_a_survey_that_is_missing_or_down_leaves_the_road_as_it_was(tmp_path, caplog):
    def broken(boxes, settings):
        raise OSError("gone")

    assert _stage(tmp_path, SimpleNamespace(), None) == (None, [])
    assert _stage(tmp_path, SimpleNamespace(road_survey=lambda b, s: None), None) == (None, [])
    assert _stage(tmp_path, SimpleNamespace(road_survey=broken), None) == (None, [])
    assert "road survey unavailable" in caplog.text
    assert section_stage.road_survey(WorkDir(tmp_path)) is None


def test_the_region_reads_victoria_s_mirror_and_credits_it_only_where_used(tmp_path):
    region = australia(55)
    e, n = region.to_xy().transform(145.5, -37.5)
    to = region.to_lonlat()
    s, xy, h = straight()
    xy = xy + (e, n)
    a, b = to.transform(*xy[100]), to.transform(*xy[200])
    path = tmp_path / "vic.sqlite"
    vic.write_mirror(path, [Stretch(shapely.LineString([a, b]), Side(RAIL, (1.0, 5.0)), length_m=100.0)], {})
    c = {"s": s, "xy": xy, "heading": h}
    got, credits = section_stage._road_survey(SimpleNamespace(vic_road_survey=str(path)), region, WorkDir(tmp_path), c,
                                              np.full(N, HALF))
    assert got.sources == {"VICTORIA"} and credits == [vic.ATTRIBUTION]
    assert (got.barrier["L"][105:195] == rs.CODES[RAIL]).all()
    assert section_stage.road_survey(WorkDir(tmp_path)).sources == {"VICTORIA"}
    assert section_stage._road_survey(SimpleNamespace(vic_road_survey=""), region, WorkDir(tmp_path), c,
                                      np.full(N, HALF)) == (None, [])
    c["xy"] = xy + (0.0, 5000.0)  # another road, which the survey isn't of
    assert section_stage._road_survey(SimpleNamespace(vic_road_survey=str(path)), region, WorkDir(tmp_path), c,
                                      np.full(N, HALF)) == (None, [])


def test_the_track_says_what_was_surveyed_and_what_is_estimated():
    coded = along(Survey([row(100, 200, left=RAIL)]))
    assert rs.notes(coded) == [rs.ATTRIBUTION_NOTE]
    mapped = along(Survey(barriers=[Barrier(shapely.LineString([(120, 6.0), (180, 6.0)]))]))
    assert rs.notes(mapped) == [rs.MAPPED_NOTE]


def test_a_measured_lane_width_holds_over_short_gaps_and_scraps_but_not_long_ones():
    def lane(x0, x1, w):
        return Stretch(shapely.LineString([(x0, 0), (x1, 0)]), lane_m=(w, w))

    lo, hi = along(Survey([lane(10, 150, 3.0), lane(151, 170, 3.6), lane(200, 300, 3.4), lane(440, 600, 2.8)],
                          broken={""})).lane
    assert np.array_equal(lo, hi, equal_nan=True)
    assert (lo[:150] == 3.0).all() and (lo[205:296] == 3.4).all() and (lo[445:] == 2.8).all()
    assert (np.diff(lo[150:200]) > 0).all() and lo[175] == pytest.approx(3.2, abs=0.05)  # not the side road's 3.6
    assert np.isnan(lo[305:435]).all()
    whole = along(Survey([lane(0, 20, 3.0), lane(100, 300, 3.4)])).lane[0]  # any other survey stays as it is
    assert (whole[:20] == 3.0).all() and np.isnan(whole[25:95]).all()


def test_the_notes_say_where_a_lane_width_was_filled_in():
    def lane(x0, x1):
        return Stretch(shapely.LineString([(x0, 0), (x1, 0)]), lane_m=(3.0, 3.0))

    held = along(Survey([lane(0, 200), lane(250, 600)], broken={""}))
    assert rs.notes(held) == [rs.MEASURED_NOTE, rs.HELD_NOTE]
    assert rs.Along.from_arrays(held.arrays()).held
    assert rs.notes(along(Survey([lane(0, 600)], broken={""}))) == [rs.MEASURED_NOTE]


def test_sydney_s_lanes_are_the_through_width_over_their_number_where_that_is_a_lane_s():
    assert [nsw.lane_m(*v) for v in ((3, 9.0), (2, 12.0), (2, 4.0), (0, 0), (0, 7.0), (4, 0), (None, 7.0),
                                     (float("nan"), 7.0), (2, float("nan")))] == [3.0] + [None] * 8
    a, b, c = ([(0, 0), (5, 0)], [(5, 0), (90, 0)], [(90, 0), (200, 0)])
    got = nsw.stretches([(shapely.MultiLineString([a]), 3, 9.0), (shapely.MultiLineString([b]), 2, 6.0),
                         (shapely.MultiLineString([c]), 2, 12.0), (None, 2, 6.0)])
    assert [(st.line.length, st.lane_m, st.left.barrier) for st in got] == [(90.0, (3.0, 3.0), None)]


def test_a_sydney_road_takes_its_lanes_from_the_mirror(tmp_path):
    from pyproj import Transformer

    path = tmp_path / "nsw.sqlite"
    lon, lat = 151.21, -33.90
    e, n = Transformer.from_crs(4326, nsw.SOURCE_EPSG, always_xy=True).transform(np.array([lon, lon + 0.004]),
                                                                                [lat, lat])
    nsw.write_mirror(path, [Stretch(shapely.LineString(np.column_stack([e, n])), lane_m=(3.05, 3.05))], {})
    x, y = Transformer.from_crs(4326, 28356, always_xy=True).transform(lon, lat)
    region = australia(56)
    settings = SimpleNamespace(nsw_road_widths=str(path), vic_road_survey="")
    got = region.road_survey([(x - 100, y - 100, x + 400, y + 100)], settings)
    assert [st.lane_m for st in got.stretches] == [(3.05, 3.05)] and got.stretches[0].source == "NSW" and got.broken == {"NSW"}
    assert region.road_survey_attributions["NSW"].licence == "CC BY 4.0"
    assert region.road_survey([(x, y, x + 1, y + 1)], SimpleNamespace(nsw_road_widths="", vic_road_survey="")) is None


def test_sydney_s_zip_is_found_in_the_hub_s_record_and_needs_a_geodatabase(tmp_path):
    import zipfile

    record = {"result": {"resources": [{"format": "PDF", "url": "a"}, {"format": "ZIP", "url": "b"}]}}
    assert nsw.zip_url(record) == "b"
    pytest.importorskip("pyogrio")
    with zipfile.ZipFile(tmp_path / "z.zip", "w") as z:
        z.writestr("readme.txt", "no roads")
    with pytest.raises(ValueError, match="no file geodatabase"):
        nsw.parse(tmp_path / "z.zip")
