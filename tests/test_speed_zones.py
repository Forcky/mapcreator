"""The State roads' speed zones (`providers.tas_list.speed_limits`, `core.speed_zones`): the mirror, matching zones to
the route by distance and bearing, which limit the furniture uses, how the zones and OSM compare, and building on
without them."""

import importlib
import importlib.util
import logging
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from mapcreator import config
from mapcreator.core import furniture, speed_zones
from mapcreator.pipeline import mesh_stage
from mapcreator.providers.tas_list import speed_limits as sl
from mapcreator.regions import TASMANIA, australia
from tests.test_furniture import FRAME, build, road


def zone(x0, x1, y=0.0, forward=60, backward=60, i=1, name="Test MR", road_no="A0001"):
    """A zone drawn from (x0, y) to (x1, y): along the route's stations where x0 < x1, against them otherwise."""
    return sl.Zone(i, road_no, "A", name, forward, backward, shapely.LineString([(x0, y), (x1, y)]))


def straight(n=1001):
    """A road heading east from the origin, a station a metre."""
    s = np.arange(n, dtype=float)
    return s, np.column_stack([s, np.zeros(n)]), np.zeros(n)


def settings(tmp_path, speed_limits=""):
    return config.Settings(cache_dir=tmp_path, work_dir=tmp_path, tas_dem_source="", tas_chm_source="",
                           overpass_url="", user_agent="", osm_index="", speed_limits=speed_limits)


# -- the mirror --------------------------------------------------------------------------------------------------------

def test_the_mirror_round_trips_and_is_read_by_box(tmp_path):
    path = tmp_path / "speed_limits.sqlite"
    sl.write_mirror(path, [zone(0, 100, i=1, forward=100, backward=80), zone(5000, 5100, i=2, backward=None)],
                    {"fetched": "2026-12-08T00:00:00+00:00", "modified": "2026-07-07"})
    got = sl.read(path, (-1, -1, 20, 20))
    assert [(z.id, z.forward, z.backward, z.name, z.road_no) for z in got.zones] == [(1, 100, 80, "Test MR", "A0001")]
    assert list(got.zones[0].line.coords) == [(0.0, 0.0), (100.0, 0.0)]
    far = sl.read(path, (4990, -10, 5010, 10)).zones
    assert len(far) == 1 and far[0].backward is None and far[0].one_way
    assert not sl.read(path, (900, 900, 901, 901)).zones
    assert not path.with_suffix(".sqlite.part").exists()
    con = sqlite3.connect(path)
    row = con.execute("SELECT licence, modified, features FROM sources").fetchone()
    assert row == ("CC BY 3.0 AU", "2026-07-07", 2)
    con.close()


@pytest.mark.parametrize("state, provider, line", [
    ("tas", "tas_list.speed_limits", "State roads' speed limits: 2 zones, 3 km (last updated 2026-07-07)"),
    ("vic", "vic.speed_zones", "Victoria's speed zones: 2 zones (last updated 2026-07-07)"),
    ("nsw", "nsw.speed_zones", "New South Wales' speed zones: 2 zones (last updated 2026-07-07)"),
    ("wa", "wa.speed_zones", "Western Australia's speed limits: 2 zones (last updated 2026-07-07)"),
])
def test_the_mirror_script_reports_its_counts_in_fixed_words(tmp_path, monkeypatch, capsys, state, provider, line):
    """A scheduled refresh reads the zone count, and Tasmania's kilometres, from this line of the script's output, and
    counts a run without them as failed."""
    spec = importlib.util.spec_from_file_location(
        "mirror_speed_limits", Path(__file__).resolve().parents[1] / "scripts" / "mirror_speed_limits.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    module = importlib.import_module(f"mapcreator.providers.{provider}")
    zones = [zone(0, 1000, i=1), zone(1000, 3000, i=2)]
    if state == "vic":  # its fetch gives the zones alone, and the date comes on its own
        monkeypatch.setattr(module, "fetch", lambda **_: zones)
        monkeypatch.setattr(module, "modified", lambda: "2026-07-07")
    else:
        monkeypatch.setattr(module, "fetch", lambda **_: (zones, "2026-07-07"))
    out = tmp_path / "mirror.sqlite"
    assert script.main(["--state", state, str(out)]) == 0
    assert line in capsys.readouterr().out.splitlines()
    assert out.exists()


def test_a_mirror_of_another_format_is_refused(tmp_path):
    path = tmp_path / "old.sqlite"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE meta (key TEXT, value TEXT)")
    con.execute("INSERT INTO meta VALUES ('format_version', '0')")
    con.commit()
    con.close()
    with pytest.raises(ValueError):
        sl.read(path, (0, 0, 1, 1))


def test_a_feature_s_limits_each_way():
    line = shapely.LineString([(0, 0), (1, 0)])
    two_way = sl.zone_from({"OBJECTID": 7, "ROAD_NO": "A0113", "CWAY_CODE": "A", "PD": 100, "CD": 80,
                            "DSG_NAME": "Tasman HWY"}, line)
    assert (two_way.forward, two_way.backward, two_way.one_way) == (100, 80, False)
    one_way = sl.zone_from({"OBJECTID": 8, "CWAY_CODE": "B", "PD": 100, "CD": 0}, line)
    assert (one_way.forward, one_way.backward, one_way.one_way) == (100, None, True)
    no_pd = sl.zone_from({"OBJECTID": 9, "PD": None, "SPEED_LIMIT_PD": 60, "CD": 60}, line)
    assert (no_pd.forward, no_pd.backward) == (60, 60)


def test_the_layer_is_read_page_by_page_and_a_multipart_zone_gives_each_part(monkeypatch):
    pages = [
        {"features": [{"attributes": {"OBJECTID": 1, "PD": 80, "CD": 80, "LAST_UPDATED": 1674518400000},
                       "geometry": {"paths": [[[0, 0], [10, 0]], [[20, 0], [30, 0]]]}}],
         "exceededTransferLimit": True},
        {"features": [{"attributes": {"OBJECTID": 2, "PD": 100, "CD": 0, "LAST_UPDATED": 1783382400000},
                       "geometry": {"paths": [[[0, 5], [10, 5]]]}},
                      {"attributes": {"OBJECTID": 3, "PD": None, "CD": None},
                       "geometry": {"paths": [[[0, 9], [1, 9]]]}}]},
    ]
    offsets = []

    def fake_get(url, params=None, **kw):
        offsets.append(params["resultOffset"])
        return SimpleNamespace(json=lambda: pages[len(offsets) - 1])

    monkeypatch.setattr(sl, "_get", fake_get)
    zones, latest = sl.fetch()
    assert offsets == [0, 1]
    assert [(z.id, z.forward, z.backward) for z in zones] == [(1, 80, 80), (10 ** 7 + 1, 80, 80), (2, 100, None)]
    assert latest == "2026-07-07"  # zone 3 has no limit either way and is left out


def test_the_attribution_names_the_custodian_and_the_licence():
    a = sl.ATTRIBUTION
    assert a.licence == "CC BY 3.0 AU" and a.licence_url == "https://creativecommons.org/licenses/by/3.0/au/"
    assert a.holder == "© State of Tasmania" and "Building Tasmania" in a.dataset and a.redistributable
    assert TASMANIA.speed_limits_attributions == {"": a}


# -- matching ----------------------------------------------------------------------------------------------------------

def test_a_zone_along_the_road_sets_both_directions_by_the_way_it_is_drawn():
    s, xy, h = straight()
    along = speed_zones.project(s, xy, h, [zone(-10, 1010, y=4.0, forward=100, backward=80)])
    assert along.covered.all()
    assert (along.forward == 100).all() and (along.backward == 80).all()
    against = speed_zones.project(s, xy, h, [zone(1010, -10, y=-4.0, forward=100, backward=80)])
    assert (against.forward == 80).all() and (against.backward == 100).all()  # drawn the other way: swapped


def test_a_one_way_carriageway_s_limit_holds_both_ways():
    s, xy, h = straight()
    got = speed_zones.project(s, xy, h, [zone(1010, -10, forward=90, backward=None)])
    assert (got.forward == 90).all() and (got.backward == 90).all()


def test_a_crossing_road_and_a_distant_one_never_match():
    s, xy, h = straight()
    crossing = sl.Zone(1, "A0002", "A", "Crossing", 100, 100, shapely.LineString([(500, -500), (500, 500)]))
    distant = zone(-10, 1010, y=speed_zones.MATCH_M + 3, i=2)
    got = speed_zones.project(s, xy, h, [crossing, distant])
    assert not got.covered.any() and np.isnan(got.forward).all()


def test_the_nearest_zone_whose_bearing_fits_wins():
    s, xy, h = straight()
    near = zone(-10, 1010, y=2.0, forward=60, i=1)
    farther = zone(-10, 1010, y=10.0, forward=100, backward=100, i=2)  # the other carriageway, further off
    got = speed_zones.project(s, xy, h, [farther, near])
    assert (got.forward == 60).all()


def test_short_matches_are_dropped_and_short_gaps_closed():
    s, xy, h = straight()
    zones = [zone(-10, 400, forward=60, i=1), zone(420, 1010, forward=80, backward=80, i=2)]  # a 20 m gap
    got = speed_zones.project(s, xy, h, zones)
    assert got.covered.all()  # the gap is closed, half from each side
    assert got.forward[405] == 60 and got.forward[415] == 80
    alone = speed_zones.project(s, xy, h, [zone(500, 500 + speed_zones.MIN_STRETCH_M - 10)])
    assert not alone.covered.any()


def test_the_route_is_read_in_boxes_along_it():
    s, xy, _ = straight(5001)
    boxes = speed_zones.boxes(xy)
    assert len(boxes) == 3
    assert boxes[0][0] == pytest.approx(-speed_zones.MATCH_M - 5) and boxes[-1][2] == pytest.approx(5000 + 20)


# -- which limit, and how the two compare ------------------------------------------------------------------------------

def test_the_zones_win_where_they_cover_and_osm_holds_elsewhere():
    s, xy, h = straight()
    osm = np.where(s < 300, 50.0, np.where(s < 700, np.nan, 70.0))
    projected = speed_zones.project(s, xy, h, [zone(200, 600, forward=60, backward=60)])
    fwd, back = speed_zones.merge(osm, projected)
    assert fwd[100] == 50 and fwd[250] == 60 and fwd[500] == 60  # the zone over OSM's 50 and over its gap
    assert np.isnan(fwd[650]) and fwd[800] == 70  # neither: NaN; beyond the zone: OSM
    assert np.array_equal(fwd, back, equal_nan=True)


def test_the_summary_counts_agreement_and_lists_disagreeing_stretches():
    s, xy, h = straight()
    osm = np.full(len(s), np.nan)
    osm[:400] = 80.0  # agrees with the zone's 80
    osm[400:700] = 100.0  # disagrees for 300 m
    zones = [zone(-10, 1010, forward=80, backward=80, name="Grasstree Hill RD", road_no="C0324")]
    projected = speed_zones.project(s, xy, h, zones)
    got = speed_zones.compare(s, osm, projected, names=["Grasstree Hill RD (C0324)"])
    assert got["covered_m"] == pytest.approx(1001)
    assert got["agree_m"] == pytest.approx(400) and got["disagree_m"] == pytest.approx(300)
    assert got["filled_m"] == pytest.approx(301) and got["osm_only_m"] == 0
    assert got["disagree"] == [{"from_m": 400.0, "to_m": 700.0, "length_m": 300.0, "osm_kmh": 100, "state_kmh": 80,
                                "road": "Grasstree Hill RD (C0324)"}]


def test_a_buffer_zone_osm_tags_one_way_counts_as_one_direction_and_short_offsets_only_counted():
    s, xy, h = straight()
    osm = np.full(len(s), 80.0)
    osm[500:520] = 60.0  # OSM puts the zone's end 20 m from where the State does
    projected = speed_zones.project(s, xy, h, [zone(-10, 1010, forward=100, backward=80)])
    got = speed_zones.compare(s, osm, projected)
    assert got["one_direction_m"] == pytest.approx(981) and got["agree_m"] == 0
    assert got["disagree"] == [] and got["disagree_at_zone_ends_m"] == pytest.approx(20)


# -- the furniture ---------------------------------------------------------------------------------------------------

def test_each_direction_s_signs_follow_its_own_limit():
    r = road(np.zeros(1001))
    fwd = np.where(r["s"] < 500, 60.0, 100.0)  # forward traffic leaves town straight onto 100
    back = np.where(r["s"] < 500, 60.0, np.where(r["s"] < 800, 80.0, 100.0))  # coming in, a buffer zone at 80
    _, same, _ = build(r, limits=fwd)
    _, info, tex = furniture.furniture(r["s"], r["xy"], r["z"], r["heading"], r["curvature"], r["half_l"],
                                       r["half_r"], r["slope_l"], r["slope_r"], r["superelevation"], fwd, FRAME,
                                       limits_reverse=back)
    assert same["speed_signs"] == 4
    assert info["speed_signs"] == 5  # forward: 100 at 500 m; reverse: 80 at 800 m and 60 at 500 m; two repeaters
    assert info["speed_limits"] == [60, 80, 100] and "speed_80" in tex.cells


def test_a_bend_s_cams_are_judged_against_the_higher_direction_s_limit():
    k = np.zeros(800)
    k[200:400] = 1 / 70.0  # about 59 km/h advisory: tight against 80 (65), not against 70 (55)
    r = road(k)
    _, at_70, _ = build(r, limits=np.full(800, 70.0))
    _, mixed, _ = furniture.furniture(r["s"], r["xy"], r["z"], r["heading"], r["curvature"], r["half_l"], r["half_r"],
                                      r["slope_l"], r["slope_r"], r["superelevation"], np.full(800, 70.0), FRAME,
                                      limits_reverse=np.full(800, 80.0))
    assert at_70["cam_curves"] == 0 and mixed["cam_curves"] == 1


# -- the mesh stage's choice, and building on without the zones --------------------------------------------------------

def centreline(n=1001):
    s, xy, h = straight(n)
    return {"s": s, "xy": xy, "heading": h, "run": np.zeros(n, int)}


def region_with(source):
    return SimpleNamespace(speed_limits=source, speed_limits_attributions={"": sl.ATTRIBUTION})


RUNS = [{"tags": {"highway": "secondary", "ref": "C324", "maxspeed": "100"}}]


def test_a_region_without_speed_zones_keeps_osm_and_writes_no_summary(tmp_path):
    fwd, back, summary, credit = mesh_stage.speed_limits(australia(53), settings(tmp_path), centreline(), RUNS)
    assert (fwd == 100).all() and (back == 100).all() and summary is None and credit == []


def test_without_the_mirror_a_state_road_gets_a_warning_and_osm(tmp_path, caplog):
    caplog.set_level(logging.WARNING)
    fwd, _, summary, credit = mesh_stage.speed_limits(TASMANIA, settings(tmp_path), centreline(), RUNS)
    assert (fwd == 100).all() and summary == {"state": "not_configured"} and credit == []
    assert "no State roads' speed limits configured" in caplog.text
    caplog.clear()
    mesh_stage.speed_limits(TASMANIA, settings(tmp_path), centreline(), [{"tags": {"highway": "residential"}}])
    assert "speed limits" not in caplog.text  # a council street: nothing to expect


def test_an_unreadable_mirror_falls_back_to_osm_with_a_warning(tmp_path, caplog):
    caplog.set_level(logging.WARNING)
    fwd, _, summary, credit = mesh_stage.speed_limits(TASMANIA, settings(tmp_path, str(tmp_path / "missing.sqlite")),
                                                      centreline(), RUNS)
    assert (fwd == 100).all() and summary == {"state": "unavailable"} and credit == []
    assert "speed limits unavailable" in caplog.text


def test_with_the_mirror_the_zones_set_the_limits_and_are_credited_only_when_used(tmp_path):
    path = tmp_path / "speed_limits.sqlite"
    sl.write_mirror(path, [zone(-10, 1010, forward=80, backward=80, name="Grasstree Hill RD", road_no="C0324")], {})
    fwd, back, summary, credit = mesh_stage.speed_limits(TASMANIA, settings(tmp_path, str(path)), centreline(), RUNS)
    assert (fwd == 80).all() and (back == 80).all() and credit == [sl.ATTRIBUTION]
    assert summary["state"] == "ok" and summary["disagree_m"] == pytest.approx(1001)
    assert summary["disagree"][0]["road"] == "Grasstree Hill RD (C0324)"
    elsewhere = centreline()
    elsewhere["xy"] = elsewhere["xy"] + [0.0, 5000.0]
    fwd, _, summary, credit = mesh_stage.speed_limits(TASMANIA, settings(tmp_path, str(path)), elsewhere, RUNS)
    assert (fwd == 100).all() and credit == [] and summary["covered_m"] == 0


def test_osm_maxspeed_still_decides_the_road_s_own_attributes():
    """The zones are furniture only: the kerbs' town-road rule reads OSM's tag, whatever a zone says."""
    from mapcreator.core import kerbs

    assert kerbs.maxspeed_kmh({"maxspeed": "50"}) == 50
    assert "speed_zones" not in open(kerbs.__file__, encoding="utf-8").read()


def test_a_longer_gap_between_like_zones_closes_only_where_the_road_stays_near_their_lines():
    s, xy, h = straight()
    drift = xy.copy()
    drift[400:700, 1] = 25.0  # the road strays 25 m off the zone's line for 300 m (a coarse line in a bend)
    zones = [zone(-10, 1010, forward=100, backward=100)]
    got = speed_zones.project(s, drift, h, zones)
    assert got.covered.all() and (got.forward == 100).all()
    detour = xy.copy()
    detour[400:700, 1] = 200.0  # a detour off the State road and back: its own road, not the zone's
    away = speed_zones.project(s, detour, h, zones)
    assert not away.covered[450:650].any() and away.covered[:390].all()


def test_a_sliver_of_another_limit_inside_a_covered_stretch_takes_its_neighbours():
    # 60 along the road 2 m off it, with a side street's 50 nearer for 9 m at 500 m, and 50 from 700 m whose two directions' ends
    # are 2 m apart: no 9 m zone, and the change at 700 m is one change, not two signs a couple of metres apart.
    s, xy, h = straight()
    zones = [zone(0, 702, y=2.0, i=1), zone(495, 504, forward=50, backward=50, i=2),
             zone(700, 1000, forward=50, backward=None, i=4), zone(1000, 702, forward=50, backward=None, i=5, y=0.5)]
    p = speed_zones.project(s, xy, h, zones)
    assert (p.forward[1:700] == 60).all() and (p.backward[1:701] == 60).all()
    assert (p.forward[702:999] == 50).all() and (p.backward[703:999] == 50).all()
    f_changes = np.flatnonzero(np.diff(p.forward[10:990])) + 10
    b_changes = np.flatnonzero(np.diff(p.backward[10:990])) + 10
    assert len(f_changes) == 1 and len(b_changes) == 1 and abs(int(f_changes[0]) - int(b_changes[0])) <= 2
