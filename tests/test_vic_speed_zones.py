"""Victoria's speed zones (`providers.vic.speed_zones`): which way each feature applies, joining a road's two
directions, dropping part-time zones, the mirror in longitude and latitude read in the route's CRS, and the region."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import shapely
from pyproj import Transformer

from mapcreator import config
from mapcreator.core import speed_zones as core
from mapcreator.pipeline import mesh_stage
from mapcreator.providers import speed_zones as mirror
from mapcreator.providers.vic import speed_zones as vsz
from mapcreator.regions import australia


def attrs(limit=60, direction="North", cond='["Normal Operation"]', oid=1, name=None):
    return {"ObjectId": oid, "speed_limit": limit, "direction": direction, "zone_conditions": cond,
            "road_name": name}


NORTH = shapely.LineString([(0, 0), (0, 100)])


@pytest.mark.parametrize("direction, fwd, back", [
    ("North", 60, None), ("NorthEast", 60, None), ("NorthWest", 60, None), ("South", None, 60),
    ("SouthEast", None, 60), ("East", 60, None), ("", 60, 60), (None, 60, 60)])
def test_a_feature_applies_the_way_its_direction_goes_along_its_line(direction, fwd, back):
    # East is 90 degrees off the line's bearing: cos 0 counts as along (an edge case only a compass word can hit).
    z = vsz.zone_from(attrs(direction=direction), NORTH, lonlat=False)
    assert (z.forward, z.backward) == (fwd, back)


def test_part_time_zones_and_zones_without_a_limit_are_dropped():
    for cond in ('["School"]', "School", ["Shop"], '["Normal Operation", "School"]', ["O", "t", "h", "e", "r"],
                 '["Seasonal"]', "Side Road Activated Speed"):
        assert vsz.zone_from(attrs(cond=cond), NORTH, lonlat=False) is None, cond
    for cond in ('["Normal Operation"]', "Normal Operation", ["Normal Operation"], None, "[]"):
        assert vsz.zone_from(attrs(cond=cond), NORTH, lonlat=False) is not None, cond
    assert vsz.zone_from(attrs(limit=0), NORTH, lonlat=False) is None
    assert vsz.zone_from(attrs(limit="80"), NORTH, lonlat=False).forward == 80


def test_the_bearing_in_longitude_and_latitude_allows_for_latitude():
    # At 60 degrees south a degree of longitude is half a degree of latitude: (1, 1) points about 27 degrees east.
    line = shapely.LineString([(145.0, -60.0), (145.001, -59.999)])
    assert vsz.bearing(line, lonlat=True) == pytest.approx(26.6, abs=0.2)
    assert vsz.bearing(line, lonlat=False) == pytest.approx(45.0)


def test_a_road_s_two_directions_on_one_line_become_one_zone_with_a_limit_each_way():
    north = vsz.zone_from(attrs(80, "North", oid=5), NORTH, lonlat=False)
    south = vsz.zone_from(attrs(60, "South", oid=4), NORTH, lonlat=False)
    drawn_back = vsz.zone_from(attrs(70, "South", oid=9), shapely.LineString([(50, 100), (50, 0)]), lonlat=False)
    drawn_back_north = vsz.zone_from(attrs(50, "North", oid=8), shapely.LineString([(50, 0), (50, 100)]),
                                     lonlat=False)
    lone = vsz.zone_from(attrs(100, "North", oid=7), shapely.LineString([(9, 0), (9, 100)]), lonlat=False)
    got = {z.id: z for z in vsz.paired([north, south, drawn_back, drawn_back_north, lone])}
    assert set(got) == {4, 7, 8}
    assert (got[4].forward, got[4].backward) == (80, 60)
    # The second line is drawn southward first: joined either way along it, its limits follow its own drawing.
    assert (got[8].forward, got[8].backward) == (70, 50) and list(got[8].line.coords)[0] == (50, 100)
    assert (got[7].forward, got[7].backward) == (100, None) and got[7].one_way


def test_the_layer_is_read_page_by_page_and_paired(monkeypatch):
    pages = [
        {"features": [{"attributes": attrs(80, "North", oid=1), "geometry": {"paths": [[[0, 0], [0, 100]]]}},
                      {"attributes": attrs(40, "North", '["School"]', oid=2),
                       "geometry": {"paths": [[[0, 100], [0, 200]]]}}],
         "exceededTransferLimit": True},
        {"features": [{"attributes": attrs(60, "South", oid=3), "geometry": {"paths": [[[0, 0], [0, 100]]]}},
                      {"attributes": attrs(100, "East", oid=4),
                       "geometry": {"paths": [[[0, 0], [100, 0]], [[200, 0], [300, 0]]]}}]},
    ]
    calls = []

    def get(url, params, **kw):
        calls.append(params)
        return pages[len(calls) - 1]

    monkeypatch.setattr(vsz, "_get", get)
    got = vsz.fetch((0, 0, 10, 10), 28355)
    assert [c["resultOffset"] for c in calls] == [0, 2]
    assert calls[0]["outSR"] == 28355 and json.loads(calls[0]["geometry"])["xmax"] == 10
    assert [(z.id, z.forward, z.backward) for z in got] == [(1, 80, 60), (4, 100, None), (10 ** 9 + 1, 100, None)]


def test_the_mirror_in_longitude_and_latitude_is_read_in_the_route_s_crs(tmp_path):
    to55 = Transformer.from_crs(4326, 28355, always_xy=True)
    line = shapely.LineString([(145.35, -37.88), (145.35, -37.87)])
    zones = [vsz.Zone(1, "", "", "Mount Dandenong Tourist Road", 60, 50, line),
             vsz.Zone(2, "", "", "", 80, None, shapely.LineString([(147.0, -37.5), (147.0, -37.49)]))]
    path = tmp_path / "vic.sqlite"
    vsz.write_mirror(path, zones, {"fetched": "2026-12-14T00:00:00+00:00", "modified": "2026-11-15"})
    x, y = to55.transform(145.35, -37.875)
    got = vsz.read(path, (x - 50, y - 50, x + 50, y + 50), 28355).zones
    assert [(z.id, z.forward, z.backward, z.label) for z in got] == [(1, 60, 50, "Mount Dandenong Tourist Road")]
    (x0, y0), (x1, y1) = got[0].line.coords
    assert (x0, y0) == pytest.approx(to55.transform(145.35, -37.88), abs=0.01)
    assert y1 - y0 == pytest.approx(1110, abs=5)
    assert got[0].label == "Mount Dandenong Tourist Road" and zones[1].label == "zone 2"


def test_a_school_zone_is_left_to_osm():
    # 60, a 300 m school zone (dropped), 60: no 40 stands at all hours; OSM's maxspeed holds over the school zone.
    raw = [(attrs(60, "East", oid=1), [(0, 0), (400, 0)]), (attrs(40, "East", '["School"]', oid=2), [(400, 0), (700, 0)]),
           (attrs(60, "East", oid=3), [(700, 0), (1000, 0)]), (attrs(60, "West", oid=4), [(0, 0), (400, 0)]),
           (attrs(60, "West", oid=6), [(700, 0), (1000, 0)])]
    zones = [z for a, xy in raw if (z := vsz.zone_from(a, shapely.LineString(xy), lonlat=False))]
    zones = vsz.paired(zones)
    s = np.arange(1001, dtype=float)
    p = core.project(s, np.column_stack([s, np.zeros_like(s)]), np.zeros_like(s), zones)
    assert (p.forward[20:390] == 60).all() and (p.forward[710:980] == 60).all() and not p.covered[420:680].any()
    fwd, back = core.merge(np.full(1001, 60.0), p)
    assert (fwd[20:980] == 60).all() and (back[20:980] == 60).all()


def settings(tmp_path, vic=""):
    s = config.Settings(cache_dir=tmp_path, work_dir=tmp_path, tas_dem_source="", tas_chm_source="",
                        overpass_url="", user_agent="", osm_index="")
    return SimpleNamespace(**{**vars(s), "vic_speed_limits": vic})


def dandenong(n=401):
    """400 m due north from a point on Mount Dandenong Tourist Road, in MGA55."""
    x, y = Transformer.from_crs(4326, 28355, always_xy=True).transform(145.35, -37.88)
    s = np.arange(n, dtype=float)
    return {"s": s, "xy": np.column_stack([np.full(n, x), y + s]), "heading": np.full(n, np.pi / 2),
            "run": np.zeros(n, int)}


RUNS = [{"tags": {"highway": "secondary", "maxspeed": "70"}}]


def test_victoria_s_regions_read_the_mirror_and_credit_dtp(tmp_path):
    region = australia(55)
    assert australia(54).speed_limits is not None and australia(56).speed_limits is None
    path = tmp_path / "vic.sqlite"
    vsz.write_mirror(path, [vsz.Zone(1, "", "", "", 60, 50, shapely.LineString([(145.35, -37.881), (145.35, -37.87)]))],
                     {})
    fwd, back, summary, credit = mesh_stage.speed_limits(region, settings(tmp_path, str(path)), dandenong(), RUNS)
    assert (fwd[50:350] == 60).all() and (back[50:350] == 50).all()
    assert credit is vsz.ATTRIBUTION and "Transport and Planning" in credit.line()
    assert summary["state"] == "ok" and summary["covered_m"] > 350


def test_without_the_mirror_victoria_warns_and_elsewhere_stays_quiet(tmp_path, caplog):
    import logging

    caplog.set_level(logging.WARNING)
    fwd, _, summary, credit = mesh_stage.speed_limits(australia(55), settings(tmp_path), dandenong(), RUNS)
    assert (fwd == 70).all() and summary == {"state": "not_configured"} and credit is None
    assert "speed limits configured" in caplog.text
    caplog.clear()
    elsewhere = dandenong()
    elsewhere["xy"] = elsewhere["xy"] + [0, 400_000]  # about 3.6 degrees north: New South Wales
    fwd, _, summary, credit = mesh_stage.speed_limits(australia(55), settings(tmp_path), elsewhere, RUNS)
    assert (fwd == 70).all() and summary["state"] == "ok" and summary["covered_m"] == 0 and credit is None
    assert not caplog.text


def test_the_common_mirror_refuses_another_format(tmp_path):
    import sqlite3

    path = tmp_path / "old.sqlite"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE meta (key TEXT, value TEXT)")
    con.execute("INSERT INTO meta VALUES ('format_version', '0')")
    con.commit()
    con.close()
    with pytest.raises(ValueError, match="format"):
        mirror.read(path, (0, 0, 1, 1), 28355)


def test_a_feature_s_pieces_are_joined_into_one_line():
    got = vsz.chains([[[0, 0], [0, 50]], [[0, 50], [0, 100]], [[0, 100], [10, 150]]])
    assert len(got) == 1 and got[0].length == pytest.approx(100 + np.hypot(10, 50))
    apart = vsz.chains([[[0, 0], [0, 50]], [[100, 0], [100, 50]]])
    assert len(apart) == 2


def test_a_road_s_two_directions_trimmed_apart_each_set_their_own_direction():
    # Northbound 80 and southbound 60, published as two one-way zones whose ends differ by 15 m and whose lines are
    # 1 m apart: the route's forward traffic (north) gets 80, its reverse 60, all along.
    north = vsz.zone_from(attrs(80, "North", oid=1), shapely.LineString([(0, -15), (0, 1015)]), lonlat=False)
    south = vsz.zone_from(attrs(60, "South", oid=2), shapely.LineString([(1, 15), (1, 985)]), lonlat=False)
    zones = vsz.paired([north, south])
    assert len(zones) == 2
    s = np.arange(1001, dtype=float)
    xy = np.column_stack([np.zeros_like(s), s])
    p = core.project(s, xy, np.full_like(s, np.pi / 2), zones)
    assert (p.forward[20:980] == 80).all() and (p.backward[20:980] == 60).all()
    # Driven the other way, the same zones swap.
    p = core.project(s, xy[::-1].copy(), np.full_like(s, -np.pi / 2), zones)
    assert (p.forward[20:980] == 60).all() and (p.backward[20:980] == 80).all()
