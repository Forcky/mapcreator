"""A road authority's bridge records (`providers.tas_list.structures`, `core.bridge_records`): the mirror, matching
them to OSM's bridges, taking a matched clearance ahead of `maxheight`, the report, and building without them."""

import sqlite3

import numpy as np
import pytest
import shapely

from mapcreator import config
from mapcreator.core import bridge_records as br
from mapcreator.core import crossings as crossings_core
from mapcreator.core import dem_age
from mapcreator.pipeline import route_stage
from mapcreator.providers.tas_list import structures as st
from mapcreator.regions import TASMANIA

ROUTE = np.array([[0.0, 0.0], [1000.0, 0.0]])  # the route runs east along y = 0


def over(xy=(500.0, 0.0), maxheight=None, **extra):
    """A road on a bridge over the route at `xy`, running north."""
    x, y = xy
    return {"id": 0, "at_m": x, "xy": [x, y], "relation": "over", "bridge": True, "way_id": 7, "name": "High Road",
            "tags": {}, "line": [[x, y - 60.0], [x, y + 60.0]], "line_at_m": 60.0,
            "route": {"way_id": 1, "tunnel": False, **({"maxheight": maxheight} if maxheight else {})}, **extra}


def under(xy=(500.0, 0.0)):
    """A road under the route's own bridge at `xy`, running north."""
    return dict(over(xy), relation="under", bridge=False)


def a_clearance(xy, metres, oid=1, **extra):
    return {"id": oid, "xy": tuple(xy), "clearance_m": metres, "lanes_m": [metres], "name": f"Structure {oid}",
            "number": f"SG {oid}", "road": "High Road", "source": st.CLEARANCES, **extra}


def a_structure(line, oid=1, **extra):
    line = shapely.LineString(line) if line is not None else None
    xy = extra.pop("xy", None) or (line.interpolate(0.5, normalized=True).coords[0] if line is not None else (0, 0))
    return {"id": oid, "xy": tuple(xy), "line": line, "asset_type": "Road Overpass", "name": f"Bridge {oid}",
            "number": f"SG {oid}", "road": "High Road", "span_type": "Super T-Beam", "max_width_m": 5.5,
            "source": st.STRUCTURES, **extra}


def records(structures=(), clearances=()):
    out = st.Records(list(structures), list(clearances))
    out.sources = {r["source"] for r in out.structures + out.clearances}
    return out


# -- the provider ------------------------------------------------------------------------------------------------------

def test_the_mirror_round_trips_joins_each_line_to_its_point_and_is_read_by_box(tmp_path):
    path = tmp_path / "structures.sqlite"
    point = {"OBJECTID": 5, "ASSET_TYPE": "Road Overpass", "STR_NAME": "Summerleas Road", "STR_NUM": "SG 6054",
             "PRI_NAME": "Summerleas Road", "SPAN_TYPE": "Super T-Beam", "MAX_WIDTH": 5.5, "TRANSEG_ID": 42}
    line = {"OBJECTID": 9, "TRANSEG_ID": 42, "PRI_NAME": "Summerleas Road"}
    clear = {"OBJECTID": 3, "ROAD_NAME": "Summerleas Road", "ASSET_NAME": "Summerleas Overpass", "ASSET_NUM": "SG 6054",
             "LANE1": 5.6, "LANE2": 5.5, "MINCLEAR": 5.5}
    st.write_mirror(path, {st.STRUCTURE: [(point, shapely.Point(100, 0))],
                           st.STRUCTURE_LINE: [(line, shapely.LineString([(100, -20), (100, 20)]))],
                           st.CLEARANCE: [(clear, shapely.Point(101, 0)), ({"OBJECTID": 4}, shapely.Point(102, 0))]},
                    {st.STRUCTURES: {"licence": st.UNCONFIRMED}})
    got = st.read(path, (90, -10, 110, 10))
    (s,) = got.structures
    assert (s["number"], s["span_type"], s["max_width_m"], s["source"]) == ("SG 6054", "Super T-Beam", 5.5,
                                                                            st.STRUCTURES)
    assert s["line"].equals(shapely.LineString([(100, -20), (100, 20)]))
    (c,) = got.clearances  # the one without a clearance isn't a record
    assert (c["clearance_m"], c["lanes_m"], c["name"]) == (5.5, [5.6, 5.5], "Summerleas Overpass")
    assert {a.licence for a in got.attributions()} == {st.UNCONFIRMED}
    assert all(not a.redistributable for a in got.attributions())
    assert [a.dataset for a in got.attributions({st.CLEARANCES})] == [st.ATTRIBUTIONS[st.CLEARANCES].dataset]
    assert len(st.read(path, (1000, 1000, 1001, 1001))) == 0
    assert not path.with_suffix(".sqlite.part").exists()
    con = sqlite3.connect(path)
    assert dict(con.execute("SELECT name, features FROM sources").fetchall()) == {st.STRUCTURES: 2,
                                                                                    st.CLEARANCES: 2}
    con.close()


def test_a_mirror_of_another_format_is_refused(tmp_path):
    path = tmp_path / "old.sqlite"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE meta (key TEXT, value TEXT)")
    con.execute("INSERT INTO meta VALUES ('format_version', '0')")
    con.commit()
    con.close()
    with pytest.raises(ValueError):
        st.read(path, (0, 0, 1, 1))


def test_a_record_s_empty_values_are_none():
    s = st.structure({"OBJECTID": 1, "SPAN_TYPE": "TBA", "MAX_WIDTH": -1.0, "STR_NAME": " "}, shapely.Point(0, 0))
    assert (s["span_type"], s["max_width_m"], s["name"]) == (None, None, None)
    c = st.clearance({"OBJECTID": 2, "LANE1": 4.6, "LANEUNDER": 4.3}, shapely.Point(0, 0))
    assert c["clearance_m"] == 4.3  # no MINCLEAR: the least lane
    assert st.clearance({"OBJECTID": 3, "LANE1": None}, shapely.Point(0, 0)) is None


# -- matching ----------------------------------------------------------------------------------------------------------

def test_a_clearance_matches_the_bridge_over_the_route_nearest_it_within_reach():
    near, far = over((500.0, 0.0)), dict(over((800.0, 0.0)), id=1)
    found = [near, far]
    n = br.annotate(found, records(clearances=[a_clearance((510.0, 5.0), 4.2), a_clearance((850.0, 0.0), 3.9, 2)]),
                    ROUTE)
    assert n == 1
    rec = near["bridge_record"]
    assert (rec["clearance_record_m"], rec["clearance_match_m"], rec["sources"]) == (4.2, 11.2, [st.CLEARANCES])
    assert rec["clearance"]["number"] == "SG 1"
    assert "bridge_record" not in far  # 50 m away: another structure's


def test_two_carriageways_under_one_structure_share_its_clearance_and_each_takes_the_nearest():
    a, b = over((500.0, 0.0)), dict(over((500.0, 0.0)), id=1, way_id=8)
    br.annotate([a, b], records(clearances=[a_clearance((500.0, 3.0), 4.4), a_clearance((500.0, 20.0), 4.0, 2)]),
                ROUTE)
    assert a["bridge_record"]["clearance_record_m"] == b["bridge_record"]["clearance_record_m"] == 4.4


def test_a_structure_matches_the_bridge_it_carries_by_its_line_s_bearing():
    across = a_structure([(500.0, -30.0), (500.0, 30.0)])  # runs north, as the road over the route does
    along = a_structure([(480.0, 2.0), (520.0, 2.0)], 2, span_type="Steel Girder")  # runs along the route
    c = over()
    br.annotate([c], records([across, along]), ROUTE)
    rec = c["bridge_record"]
    assert (rec["span_type"], rec["max_width_m"], rec["structure_match_m"]) == ("Super T-Beam", 5.5, 0.0)
    assert rec["structure"] == {"name": "Bridge 1", "number": "SG 1", "asset_type": "Road Overpass",
                                "road": "High Road", "by": "line"}
    u = under()  # the route's own bridge over the road: the structure along the route is its
    br.annotate([u], records([across, along]), ROUTE)
    assert u["bridge_record"]["span_type"] == "Steel Girder"


def test_a_clearance_numbered_as_the_crossing_s_structure_is_its_own_though_further_off():
    bridge = a_structure([(500.0, -60.0), (500.0, 60.0)], 6054, number="SG 6054")  # a wide overpass
    numbered = a_clearance((500.0, 45.0), 5.5, 1, number="sg  6054")  # over the other carriageway
    other = a_clearance((520.0, 0.0), 4.0, 2, number="Not provided")
    c = over()
    br.annotate([c], records([bridge], [numbered, other]), ROUTE)
    rec = c["bridge_record"]
    assert (rec["clearance_record_m"], rec["clearance_match_m"], rec["clearance"]["by"]) == (5.5, 45.0, "number")
    c = over()  # without the structure, by place: the nearer one
    br.annotate([c], records([], [numbered, other]), ROUTE)
    assert (c["bridge_record"]["clearance_record_m"], c["bridge_record"]["clearance"]["by"]) == (4.0, "place")
    far = a_clearance((500.0, 95.0), 5.5, 1, number="SG 6054")
    c = over()
    br.annotate([c], records([bridge], [far]), ROUTE)
    assert "clearance_record_m" not in c["bridge_record"]  # 95 m off: not this crossing's


def test_a_structure_without_a_line_matches_by_its_point_and_far_ones_not_at_all():
    c = over()
    br.annotate([c], records([a_structure(None, xy=(520.0, 10.0))]), ROUTE)
    assert c["bridge_record"]["structure"]["by"] == "point"
    assert c["bridge_record"]["structure_match_m"] == pytest.approx(22.4, abs=0.1)
    c = over()
    assert br.annotate([c], records([a_structure(None, xy=(600.0, 0.0)),
                                     a_structure([(560.0, -30.0), (560.0, 30.0)], 2)]), ROUTE) == 0
    assert "bridge_record" not in c


def test_the_route_s_own_bridges_are_matched_to_the_structure_carrying_them():
    runs = [{"from_m": 0.0, "to_m": 480.0, "way_id": 1, "tags": {}},
            {"from_m": 480.0, "to_m": 540.0, "way_id": 2, "tags": {"bridge": "yes", "name": "Creek Road"}},
            {"from_m": 540.0, "to_m": 1000.0, "way_id": 3, "tags": {}}]
    got = br.route_bridges(runs, ROUTE, records([a_structure([(470.0, 1.0), (545.0, 1.0)], 4,
                                                            asset_type="Bridge")]))
    (b,) = got
    assert (b["way_id"], b["name"], b["structure"]["number"], b["structure_match_m"]) == (2, "Creek Road", "SG 4", 1.0)
    (b,) = br.route_bridges(runs, ROUTE, records())
    assert "structure" not in b


# -- a matched clearance ahead of OSM's maxheight ----------------------------------------------------------------------

def test_a_matched_record_s_clearance_is_taken_ahead_of_maxheight():
    c = over(maxheight="4.3", bridge_record={"clearance_record_m": 4.1})
    assert crossings_core.signed_under(c) == (4.1, crossings_core.RECORD)
    assert crossings_core.osm_signed_under(c) == (4.3, "route")
    assert crossings_core.signed_under(over(maxheight="4.3")) == (4.3, "route")  # without one, as before
    u = dict(under(), bridge_record={"clearance_record_m": 3.0})  # the room for the road below the route's bridge
    assert crossings_core.signed_under(u) == (None, None)


def test_a_low_bridge_s_record_is_the_bar_its_profile_is_judged_by():
    s = np.arange(0.0, 1001.0)
    z = np.zeros_like(s)
    top = lambda x, y: np.full(np.shape(x), 4.2)  # noqa: E731 - the bridge's ends 4.2 m over the route
    c = over(maxheight="4.5", bridge_record={"clearance_record_m": 3.8})
    c["way_length_m"] = 120.0
    (b,) = dem_age.judge([c], [500.0], s, z, z, np.ones(len(s), bool), top).bridges
    assert (b.verdict, b.signed_m) == ("holds", 3.8)  # OSM's 4.5 m alone would say the data predates it


# -- the report --------------------------------------------------------------------------------------------------------

def test_the_report_sets_each_bridge_s_osm_clearance_against_its_record():
    found = [dict(over(maxheight="4.3"), id=0, bridge_record={"clearance_record_m": 4.1, "clearance_match_m": 3.0,
                                                              "clearance": {"name": "A"}}),
             dict(over(maxheight="4.3"), id=1, bridge_record={"clearance_record_m": 4.3, "clearance": {}}),
             dict(over(), id=2, bridge_record={"clearance_record_m": 5.4, "clearance": {}}),
             dict(over(maxheight="3.9"), id=3),
             dict(over(), id=4),
             dict(under(), id=5, bridge_record={"clearance_record_m": 4.0, "clearance": {}})]
    got = {r["crossing"]: r for r in br.report(found, "crossings")}
    assert sorted(got) == [0, 1, 2, 3]
    assert (got[0]["verdict"], got[0]["difference_m"], got[0]["record"], got[0]["match_m"]) == ("disagree", -0.2,
                                                                                                "A", 3.0)
    assert [got[k]["verdict"] for k in (1, 2, 3)] == ["agree", "record_only", "osm_only"]


# -- without records ---------------------------------------------------------------------------------------------------

class _Route:
    xy = ROUTE


def test_without_the_setting_no_records_are_read_and_nothing_changes(monkeypatch):
    monkeypatch.delenv("MAPCREATOR_STRUCTURES", raising=False)
    settings = config.load()
    assert settings.structures == ""
    assert TASMANIA.structures([(0, 0, 1, 1)], settings) is None

    class Region:
        def structures(self, boxes, settings):
            raise AssertionError("not asked")

    assert route_stage._bridge_records(_Route(), Region(), settings) == (None, None)
    c = over(maxheight="4.3")
    before = dict(c)
    assert br.annotate([c], records(), ROUTE) == 0 and c == before


def test_records_that_can_t_be_read_leave_osm_s_clearances_with_a_warning(monkeypatch, caplog):
    monkeypatch.setenv("MAPCREATOR_STRUCTURES", "missing.sqlite")
    settings = config.load()

    class Region:
        def structures(self, boxes, settings):
            raise OSError("no such file")

    assert route_stage._bridge_records(_Route(), Region(), settings) == (None, "unavailable")
    assert "bridge records unavailable" in caplog.text


def test_the_route_stage_writes_the_report_and_credits_only_the_sources_matched(tmp_path):
    from mapcreator.pipeline import track_stage
    from mapcreator.pipeline.workdir import WorkDir

    work = WorkDir(tmp_path / "work")
    matched = over(maxheight="4.4", bridge_record={"clearance_record_m": 4.6, "clearance_match_m": 8.9,
                                                   "clearance": {"name": "Paterson Bridge"},
                                                   "sources": [st.CLEARANCES]})
    work.write_json(route_stage.STAGE, route_stage.CROSSINGS, {"version": 1, "crossings": [matched], "unresolved": []})

    class Region:
        epsg = 28355
        attributions = ()

    recs = records([a_structure([(0.0, 500.0), (10.0, 500.0)], 9)], [a_clearance((500.0, 9.0), 4.6)])
    out = route_stage._write_bridge_records(recs, "ok", _Route(), [], Region(), work)
    assert out["bridge_records"] == {"state": "ok", "matched": 1, "route_bridges_matched": 0, "agree": 0,
                                     "disagree": 1, "record_only": 0, "osm_only": 0,
                                     "disagreements": [{"file": "crossings", "crossing": 0, "name": "High Road",
                                                        "osm_maxheight_m": 4.4, "record_m": 4.6,
                                                        "difference_m": 0.2}]}
    doc = work.read_json(route_stage.STAGE, route_stage.BRIDGE_RECORDS)
    assert doc["in_box"] == {"structures": 1, "clearances": 1} and doc["clearances"][0]["verdict"] == "disagree"
    credited = [a.dataset for a in track_stage._attributions(Region(), work)]
    assert credited == [st.ATTRIBUTIONS[st.CLEARANCES].dataset]  # the structure matched nothing
