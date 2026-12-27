"""The councils' own road widths (`providers.councils.road_widths`, `core.kerbs.measured_widths`): the lists as the
mirror's rows, which streets take them, and building on without them."""

import json
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from mapcreator import regions
from mapcreator.core import kerbs
from mapcreator.core import section as sec
from mapcreator.providers.councils import kerb_lines as kl
from mapcreator.providers.councils import road_widths as rw
from tests.test_kerb_lines import lines
from tests.test_kerbs import plan_of, straight, town

LOGAN_AT = (510000.0, 6930000.0)


def council(width=10.0, y=0.0, x0=0.0, x1=1000.0, source=rw.LOGAN):
    return rw.Width(shapely.LineString([(x0, y), (x1, y)]), width, source)


def widths(*rows):
    return lambda boxes: list(rows)


def lip_to_lip(p, at=500):
    return p.half["L"][at] + p.half["R"][at]


# -- the lists and the mirror ------------------------------------------------------------------------------------------

def feature(width, paths=(((0, 0), (10, 0)),), **a):
    return {"attributes": {"OBJECTID": 1, "Width_m": width} | a, "geometry": {"paths": [list(p) for p in paths]}}


def test_a_council_s_lengths_are_taken_with_their_width():
    rows = rw.widths(rw.LOGAN, [
        feature(7.5), feature(0), feature(None), feature(71.0), feature("8"), feature("wide"), feature(1.0),
        feature(9.0, paths=(((0, 0, 5), (10, 0, 5)), ((20, 0, 5), (30, 0, 5)), ((40, 0, 5),))),
        {"attributes": {"Width_m": 7.0}, "geometry": None}])
    assert [r.width_m for r in rows] == [7.5, 8.0, 9.0, 9.0]
    assert all(r.source == rw.LOGAN and not r.line.has_z for r in rows)


def test_each_council_is_asked_for_its_sealed_roads_a_page_at_a_time(monkeypatch):
    asked = []

    def get(url, params=None, **kw):
        asked.append((url, params))
        k = len(asked)
        return SimpleNamespace(json=lambda: {"features": [feature(7.0, FID=k, SurfWdth=7.0, WIDTH=7.0, OBJECTID=k)],
                                             "exceededTransferLimit": k < 2})

    monkeypatch.setattr(kl, "_get", get)
    assert len(rw.fetch(rw.SUNSHINE_COAST, (1, 2, 3, 4))) == 2
    assert "SealUnseal = 'Sealed'" in asked[0][1]["where"] and asked[1][1]["where"].endswith("OBJECTID > 1")
    assert asked[0][1]["outSR"] == asked[0][1]["inSR"] == 28356 and asked[0][1]["geometry"] == "1,2,3,4"
    asked.clear()
    assert len(rw.fetch(rw.PALMERSTON)) == 2
    assert asked[1][1]["where"].endswith("FID > 1") and asked[0][1]["outSR"] == 28352 and "geometry" not in asked[0][1]


def test_a_refused_query_is_an_error_not_an_empty_council(monkeypatch):
    monkeypatch.setattr(kl, "_get", lambda *a, **k: SimpleNamespace(json=lambda: {"error": {"code": 400}}))
    with pytest.raises(RuntimeError):
        rw.fetch(rw.LOGAN)


def mirror(path, rows=None):
    x, y = LOGAN_AT
    rows = rows if rows is not None else {rw.LOGAN: [council(9.0, y, x, x + 100)],
                                          rw.PALMERSTON: [council(6.0, y, x, x + 100, rw.PALMERSTON)]}
    kl.write_mirror(path, {}, {rw.LOGAN: {"url": "u", "licence": "CC BY 3.0 AU"}}, road_widths=rows or None)
    return SimpleNamespace(kerb_lines=str(path), act_assets="")


def test_the_mirror_round_trips_and_a_box_meets_its_own_zone_s_councils_only(tmp_path):
    settings = mirror(tmp_path / "m.sqlite")
    x, y = LOGAN_AT
    box = (x - 5, y - 5, x + 5, y + 5)
    got, = rw.read(settings.kerb_lines, box, 28356)
    assert (got.source, got.width_m, got.line.length) == (rw.LOGAN, 9.0, 100.0)
    assert rw.read(settings.kerb_lines, (x, y + 50, x + 5, y + 60), 28356) == []
    assert rw.read(settings.kerb_lines, box, 28352) == []  # the same numbers in Palmerston's zone are elsewhere
    with sqlite3.connect(settings.kerb_lines) as con:
        assert con.execute("SELECT licence, features FROM sources WHERE name = ?", (rw.LOGAN,)).fetchone() == (
            "CC BY 3.0 AU", 1)
        con.execute("UPDATE meta SET value = '0' WHERE key = 'road_widths_format_version'")
    with pytest.raises(ValueError):
        rw.read(settings.kerb_lines, box, 28356)


def test_the_region_gives_widths_where_a_council_does_and_the_mirror_has_them(tmp_path):
    settings = mirror(tmp_path / "m.sqlite")
    x, y = LOGAN_AT
    box, far = (x - 5, y - 5, x + 5, y + 5), (320000.0, 5815000.0, 321000.0, 5816000.0)
    region = regions.australia(56)
    assert len(region.road_widths([box, box], settings)) == 1
    assert region.road_widths([far], settings) is None
    assert region.road_widths([box], SimpleNamespace(kerb_lines=None)) is None
    assert region.road_widths([box], mirror(tmp_path / "old.sqlite", rows={})) is None  # written before the widths
    assert regions.australia(52).road_widths is not None
    assert regions.australia(55).road_widths is None and regions.TASMANIA.road_widths is None


def test_every_source_is_credited_under_an_open_licence():
    assert set(rw.ATTRIBUTIONS) == set(rw.SOURCES)
    assert {a.licence for a in rw.ATTRIBUTIONS.values()} == {"CC BY 3.0 AU", "CC BY 4.0"}


# -- the streets -------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("wide", [5.0, 7.0, 10.0, 14.0])
def test_a_kerbed_street_is_as_wide_as_its_council_says_narrower_or_wider_than_the_rule(wide):
    p = plan_of(widths=widths(council(wide)))
    assert lip_to_lip(p) == pytest.approx(wide, abs=0.02)
    assert p.half["L"][500] == pytest.approx(p.half["R"][500])  # evenly about OSM's line
    assert p.council == {rw.LOGAN} and p.council_kerb["L"][500]
    assert p.summary["measured_width_m"] > 350
    assert "as wide as the council measured" in kerbs.summary_line(p.summary)


def test_a_width_doesn_t_kerb_a_road_the_rule_leaves_bare():
    asked = []
    p = plan_of(centroids=np.zeros((0, 2)), widths=lambda boxes: asked.append(boxes) or [council(10.0)])
    assert not p.any() and not asked
    rule, p = plan_of(), plan_of(widths=widths(council(10.0)))
    assert np.array_equal(rule.kerb["L"], p.kerb["L"])
    assert np.allclose(p.half["L"][:200], 3.0)  # outside the town the road is as it was


@pytest.mark.parametrize("tags, row", [
    ({"highway": "residential", "width": "6"}, council(10.0)),  # OSM's own width
    ({"highway": "residential"}, council(8.0, y=5.5)),  # another road's line: a service road's
    ({"highway": "residential", "oneway": "yes"}, council(14.0, y=4.0)),  # the line of both carriageways
    ({"highway": "secondary", "lanes": "4"}, council(7.0)),  # one carriageway of four lanes
    ({"highway": "residential"}, rw.Width(shapely.LineString([(500, -300), (500, 300)]), 12.0, rw.LOGAN)),  # across
])
def test_a_width_that_isn_t_this_road_s_leaves_the_rule_s(tags, row):
    rule, p = plan_of(tags), plan_of(tags, widths=widths(row))
    assert np.allclose(rule.half["L"], p.half["L"]) and not p.council and not p.council_kerb


def test_a_divided_road_s_carriageway_keeps_the_rule_s_width():
    rule = plan_of(divided_runs=[True])
    p = plan_of(divided_runs=[True], widths=widths(council(16.0)))
    assert np.allclose(rule.half["L"], p.half["L"]) and not p.council


def test_the_nearest_line_running_the_road_s_way_is_the_road_s():
    p = plan_of(widths=widths(council(14.0, y=4.0), council(9.0, y=1.0),
                              rw.Width(shapely.LineString([(500, -300), (500, 300)]), 5.0, rw.LOGAN)))
    assert lip_to_lip(p) == pytest.approx(9.0, abs=0.02)


def test_a_change_of_width_is_eased_and_a_gap_is_held_only_so_far():
    p = plan_of(widths=widths(council(7.0, x1=450.0), council(11.0, x0=450.0, x1=550.0)))
    half = p.half["L"]
    assert half[420] == pytest.approx(3.5, abs=0.05) and half[500] == pytest.approx(5.5, abs=0.05)
    assert np.abs(np.diff(half[300:700])).max() < 0.15
    rule = plan_of()
    assert half[620] == pytest.approx(rule.half["L"][620], abs=0.05)  # past the council's lines
    assert not p.council_kerb["L"][650] and p.council_kerb["L"][560]


def test_a_council_s_kerb_line_comes_before_a_width():
    p = plan_of(council=lambda boxes: lines(kerb_y=(5.2, -4.4)), widths=widths(council(12.0)))
    assert p.half["L"][500] + kerbs.CHANNEL_M == pytest.approx(5.2, abs=0.05) and p.council == {kl.HOBART}


def test_the_widest_and_narrowest_streets_stay_a_road():
    assert lip_to_lip(plan_of(widths=widths(council(3.0)))) == pytest.approx(2 * kerbs.COUNCIL_MIN_HALF_M, abs=0.02)
    assert rw.SEALED_M[1] <= sec.MAX_WIDTH


# -- the build ---------------------------------------------------------------------------------------------------------

def section_plan(tmp_path, source):
    from mapcreator import config
    from mapcreator.job import Job
    from mapcreator.pipeline import route_stage, section_stage
    from mapcreator.pipeline.workdir import WorkDir

    n = 1001
    s, xy, heading = straight(n)
    work = WorkDir(tmp_path)
    np.savez_compressed(work.stage(route_stage.STAGE) / "route.npz", xy=xy)
    houses = [shapely.box(x, y, x + 8, y + 10) for x, y in town(300, 700)]
    region = SimpleNamespace(epsg=28356, buildings=lambda bbox, st: houses, parcels=None, buildings_attribution=None,
                             parcels_attribution=None, kerb_lines=None, road_widths=source,
                             to_lonlat=lambda: SimpleNamespace(transform=lambda x, y: (x, y)))
    job = Job.model_validate({"track_id": "t", "junctions": "none",
                              "waypoints": [{"lon": 153.1, "lat": -27.7}, {"lon": 153.2, "lat": -27.7}]})
    p = section_stage._kerbs(job, config.load(), region, work, {"s": s, "xy": xy, "heading": heading,
                                                                "run": np.zeros(n, int)},
                             [{"tags": {"highway": "residential"}}], np.full(n, 3.0), np.zeros(n, bool))
    return p, work.stage(section_stage.STAGE)


def test_a_track_with_measured_widths_credits_the_council_and_lists_its_kerbs(tmp_path):
    p, folder = section_plan(tmp_path, lambda boxes, st: [council(10.0, x1=500.0)])
    assert lip_to_lip(p, 450) == pytest.approx(10.0, abs=0.02)
    assert "Logan City Council" in json.dumps(json.loads((folder / "attributions.json").read_text(encoding="utf-8")))
    listed = (folder / "combined_kerbs.geojson").read_text(encoding="utf-8")
    assert "Logan City Council" in listed and "OpenStreetMap" in listed


def test_the_width_without_the_council_s_is_kept_for_the_centreline_file():
    rule, p = plan_of(), plan_of(widths=widths(council(10.0)))
    assert np.allclose(p.unsurveyed_width, rule.half["L"] + rule.half["R"])
    assert rule.unsurveyed_width is None
    # A council's kerb lines aren't a road dataset: they stay in it, as they are without the widths.
    kerbed = dict(council=lambda boxes: lines(kerb_y=(5.2, -4.4), x1=400.0))
    alone, both = plan_of(**kerbed), plan_of(**kerbed, widths=widths(council(12.0)))
    assert alone.unsurveyed_width is None
    assert np.allclose(both.unsurveyed_width, alone.half["L"] + alone.half["R"])


def test_the_centreline_file_leaves_the_council_s_widths_out(tmp_path):
    from mapcreator.pipeline import track_stage

    n = 101
    s, xy, _ = straight(n)
    c = {"s": s, "xy": xy, "z": np.zeros(n)}
    sec_ = {"half_left": np.full(n, 5.0), "half_right": np.full(n, 5.0), "superelevation": np.zeros(n),
            "unsealed": np.zeros(n, bool), "style": np.zeros(n, int), "s": s}
    args = (SimpleNamespace(track_id="t", circuit=False), c)
    rest = (SimpleNamespace(height_datum="AHD"), SimpleNamespace(transform=lambda x, y: (x, y)), [])
    for extra, wide in (({}, 10.0), ({"unsurveyed_width": np.full(n, 7.1)}, 7.1)):
        track_stage._write_centreline(tmp_path, *args, sec_ | extra, *rest)
        doc = json.loads((tmp_path / "centreline.geojson").read_text(encoding="utf-8"))
        assert set(doc["features"][0]["properties"]["width_m"]) == {wide}


def test_widths_that_can_t_be_read_leave_the_rule_s_and_the_build_goes_on(tmp_path, caplog):
    def broken(boxes, settings):
        raise sqlite3.DatabaseError("not a database")

    p, folder = section_plan(tmp_path, broken)
    assert p.any() and not p.council and "road widths unavailable" in caplog.text
    assert lip_to_lip(p) == pytest.approx(kerbs.LOCAL_KERB_TO_KERB_M - 2 * kerbs.CHANNEL_M, abs=0.02)
