"""The State DEM's release follows its source (`providers.tas_list.dem.release`): from the file's name, a sidecar, or
the 2021 release assumed; and that date carries through to the surveys it holds, where it's LiDAR, the bridges it
holds (`core.dem_age`), the project DEMs ranked over it (`tas_list.elevation`) and the credit."""

import datetime as dt
import json
import logging
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from mapcreator import config
from mapcreator.core import dem_age
from mapcreator.pipeline import profile_stage, track_stage
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.providers.base import OSM, TAS_DEM
from mapcreator.providers.tas_list import dem
from mapcreator.providers.tas_list import elevation as el

RELEASE_2026 = dt.date(2026, 8, 7)
NRE = ("Tracks derived from LiDAR data from the Department of Natural Resources and Environment Tasmania, "
       "© State of Tasmania.")


def ms(y, m, d):
    return dt.datetime(y, m, d, tzinfo=dt.UTC).timestamp() * 1000


def square(x0, y0, x1, y1):  # clockwise, as Esri writes outer rings
    return [[x0, y0], [x0, y1], [x1, y1], [x1, y0], [x0, y0]]


def feature(name, done, box, ppm="4 pls/m²", acc="≤ 0.30m (95%)", area=None):
    attributes = {"PROJ_NAME": name, "COMPLETED": ms(*done), "PPM": ppm, "VER_ACC": acc}
    if area is not None:
        attributes["AREA_NAME"] = area
    return {"attributes": attributes, "geometry": {"rings": [square(*box)]}}


# Over Kingston: the 2011 survey both releases hold, and Kingborough 2022, which only the 2026 release holds.
KINGSTON = [feature("Mount Wellington 2011", (2011, 1, 28), (500000, 5250000, 501000, 5251000), ppm="1 pls/m²",
                    acc="≤ 0.15m (68%)"),
            feature("Kingborough 2022", (2022, 2, 24), (500000, 5250000, 502000, 5251000))]


def write_dem(path, z=100.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", width=600, height=600, count=1, dtype="float32", crs="EPSG:28355",
                       transform=from_origin(500000.0, 5251000.0, 2.0, 2.0), nodata=-9999.0, tiled=True,
                       blockxsize=512, blockysize=512) as ds:
        ds.write(np.full((1, 600, 600), z, dtype="float32"))
    return path


@pytest.fixture
def warnings_once():
    """A clean slate for the once-a-process warning."""
    dem._assumed.clear()
    yield
    dem._assumed.clear()


# -- finding the release -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("source", [
    "Tas_DEM_2m_2026-08-07.tif",
    "/srv/mirror/Tas_DEM_2m_2026-08-07.tif",
    r"D:\mirror\Tas_DEM_2m_2026-08-07.tif",
    "/vsicurl/https://example.org/images/Tas_DEM_2m_2026-08-07.tif",
    "/vsicurl/https://example.org/images/Tas_DEM_2m_2026-08-07.tif?version=2",
])
def test_the_release_is_read_from_the_file_s_name(source, caplog, warnings_once):
    with caplog.at_level(logging.WARNING):
        assert dem.release(source) == (RELEASE_2026, "name")
    assert not caplog.records


def test_the_default_public_copy_is_the_2021_release_without_a_warning(caplog, warnings_once):
    with caplog.at_level(logging.WARNING):
        assert dem.release(config.DEFAULT_TAS_DEM) == (dem.DEM_DATE, "name")
    assert not caplog.records


def test_a_date_that_isn_t_one_is_passed_over():
    assert dem._date_in("dem_2026-13-40_2026-08-07.tif") == RELEASE_2026
    assert dem._date_in("dem_v2.tif") is None


@pytest.mark.parametrize("side", ["state_dem.tif.json", "state_dem.json"])
def test_a_renamed_mirror_takes_its_release_from_a_sidecar(tmp_path, side, caplog, warnings_once):
    (tmp_path / side).write_text(json.dumps({"release": "2026-08-07"}), encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        assert dem.release(str(tmp_path / "state_dem.tif")) == (RELEASE_2026, "sidecar")
    assert not caplog.records


def test_a_sidecar_that_can_t_be_read_fails_rather_than_guess(tmp_path):
    (tmp_path / "state_dem.tif.json").write_text('{"released": "2026-08-07"}', encoding="utf-8")
    with pytest.raises(ValueError, match="release"):
        dem.release(str(tmp_path / "state_dem.tif"))
    (tmp_path / "state_dem.tif.json").write_text('{"release": "7 Aug 2026"}', encoding="utf-8")
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        dem.release(str(tmp_path / "state_dem.tif"))


def test_an_undated_local_file_is_assumed_the_2021_release_with_one_warning(tmp_path, caplog, warnings_once):
    source = str(tmp_path / "state_dem.tif")
    with caplog.at_level(logging.WARNING):
        assert dem.release(source) == (dem.DEM_DATE, "assumed")
        assert dem.release(source) == (dem.DEM_DATE, "assumed")
    (record,) = caplog.records
    assert "state_dem.tif" in record.getMessage() and "2021-08-14" in record.getMessage()


def test_each_source_keeps_its_own_release_tiles_and_credit(tmp_path, warnings_once):
    old = dem.TasDem(str(write_dem(tmp_path / "a" / "dem.tif", 100.0)), tmp_path / "cache", workers=1)
    new = dem.TasDem(str(write_dem(tmp_path / "b" / "Tas_DEM_2m_2026-08-07.tif", 101.0)), tmp_path / "cache",
                     workers=1)
    assert (old.dem_date, old.dem_date_from) == (dem.DEM_DATE, "assumed")
    assert (new.dem_date, new.dem_date_from) == (RELEASE_2026, "name")
    assert old.dem_date == dem.DEM_DATE  # not changed by the newer source read after it
    assert [a.dataset for a in old.attributions] == ["Tasmania 2 m DEM (2021-08-14 release)"]
    assert [a.dataset for a in new.attributions] == ["Tasmania 2 m DEM (2026-08-07 release)"]
    assert new.cache.parent.name == "2026-08-07" and old.cache.parent.name == "tas_dem"


def test_a_mirror_replaced_in_place_by_a_newer_release_doesn_t_read_the_older_tiles(tmp_path, warnings_once):
    path = write_dem(tmp_path / "mirror" / "state_dem.tif", 100.0)
    line = np.array([[500100.0, 5250500.0], [500300.0, 5250500.0]])
    first = dem.TasDem(str(path), tmp_path / "cache", workers=1)
    first.load_corridor(line, 20.0)
    assert first.sample([500200.0], [5250500.0])[0] == pytest.approx(100.0)
    write_dem(path, 101.0)  # the 2026 release copied over it, dated by its sidecar
    (tmp_path / "mirror" / "state_dem.tif.json").write_text('{"release": "2026-08-07"}', encoding="utf-8")
    second = dem.TasDem(str(path), tmp_path / "cache", workers=1)
    second.load_corridor(line, 20.0)
    assert second.dem_date == RELEASE_2026
    assert second.sample([500200.0], [5250500.0])[0] == pytest.approx(101.0)


# -- what the release holds --------------------------------------------------------------------------------------------

def test_a_survey_finished_before_the_release_is_in_it():
    xy = [[500500.0, 5250500.0], [501500.0, 5250500.0]]
    old = dem.surveys_in(KINGSTON, xy)  # the 2021 release, as before
    new = dem.surveys_in(KINGSTON, xy, RELEASE_2026)
    assert [(v["name"], v["in_dem"]) for v in old[0]] == [("Mount Wellington 2011", True), ("Kingborough 2022", False)]
    assert [(v["name"], v["in_dem"]) for v in new[0]] == [("Mount Wellington 2011", True), ("Kingborough 2022", True)]
    assert [v["in_dem"] for v in new[1]] == [True]
    # Finished on the day of the release isn't in it; the day before is.
    on_the_day = [feature("Same day", (2026, 8, 7), (500000, 5250000, 501000, 5251000)),
                  feature("Day before", (2026, 8, 6), (500000, 5250000, 501000, 5251000))]
    assert {v["name"]: v["in_dem"] for v in dem.surveys_in(on_the_day, xy[:1], RELEASE_2026)[0]} == {
        "Day before": True, "Same day": False}


def test_the_lidar_mask_follows_the_release(tmp_path, monkeypatch, warnings_once):
    monkeypatch.setattr(dem.lidar_index, "projects", lambda *a, **k: KINGSTON)
    xy = np.array([[500500.0, 5250500.0], [501500.0, 5250500.0], [503000.0, 5250500.0]])
    assert dem.lidar_mask_in(KINGSTON, xy).tolist() == [True, False, False]
    assert dem.lidar_mask_in(KINGSTON, xy, RELEASE_2026).tolist() == [True, True, False]
    new = dem.TasDem(str(write_dem(tmp_path / "Tas_DEM_2m_2026-08-07.tif")), tmp_path / "cache", workers=1)
    old = dem.TasDem(str(write_dem(tmp_path / "old" / "dem.tif")), tmp_path / "cache", workers=1)
    assert new.lidar_mask(xy).tolist() == [True, True, False]
    assert old.lidar_mask(xy).tolist() == [True, False, False]
    assert [v["in_dem"] for v in new.surveys(xy[1:2])[0]] == [True]
    assert [v["in_dem"] for v in old.surveys(xy[1:2])[0]] == [False]


# -- the bridges it holds (`core.dem_age`) -----------------------------------------------------------------------------

S = np.arange(0.0, 1001.0)


def _over(x=500.0):
    return {"id": 0, "at_m": x, "xy": [x, 0.0], "relation": "over", "way_id": 7, "highway": "trunk",
            "name": "Huon Highway", "tags": {"highway": "trunk", "ref": "A6", "bridge": "yes"}, "bridge": True,
            "line": [[x, -25.0], [x, 25.0]], "line_at_m": 25.0, "way_length_m": 50.0,
            "route": {"way_id": 1, "bridge": False, "tunnel": False}}


def _judge(embankment, surveys, release):
    def sample(x, y):
        return 100.0 + embankment * (np.abs(np.asarray(y, float)) >= 20.0) + 0.0 * np.asarray(x, float)
    z = sample(S, np.zeros_like(S))
    return dem_age.judge([_over()], [500.0], S, z, z, np.ones(len(S), bool), sample, surveys=surveys,
                         dem_release=release)


def test_the_newer_release_holds_the_newer_survey_and_the_bridge_on_it():
    xy = [[500500.0, 5250500.0]]
    # The 2021 release: the old crossroads, and Kingborough 2022 named as newer than the data.
    (old,) = (rep := _judge(0.0, dem.surveys_in(KINGSTON, xy), dem.DEM_DATE)).bridges
    assert old.verdict == "predates" and [v["name"] for v in old.newer_surveys] == ["Kingborough 2022"]
    assert "Kingborough 2022 is newer, but builds can't use it yet" in rep.warnings()[0]
    assert rep.as_dict()["dem_release"] == "2021-08-14"
    # The 2026-08-07 release holds Kingborough 2022, which shows the interchange: the bridge holds, nothing predates.
    rep = _judge(6.5, dem.surveys_in(KINGSTON, xy, RELEASE_2026), RELEASE_2026)
    (new,) = rep.bridges
    assert new.verdict == "holds" and new.newer_surveys == []
    assert [v["name"] for v in new.surveys] == ["Mount Wellington 2011", "Kingborough 2022"]
    assert rep.warnings() == [] and rep.summary()["bridges_dem_predates"] == 0
    assert rep.as_dict()["dem_release"] == "2026-08-07"
    # Were it still too low on the new release, the warning would name the survey it holds, not a newer one.
    (low,) = _judge(0.0, dem.surveys_in(KINGSTON, xy, RELEASE_2026), RELEASE_2026).bridges
    assert "its newest LiDAR there is Kingborough 2022, finished February 2022" in low.detail()
    assert "newer" not in low.detail()


def test_the_profile_stage_records_the_release_it_judged(tmp_path, monkeypatch):
    from mapcreator.job import Job, Waypoint
    from mapcreator.pipeline import route_stage

    class Dem:
        resolution_m, dem_date = 2.0, RELEASE_2026

        def load_corridor(self, xy, m):
            return 1

        def sample(self, x, y):
            return np.full(np.shape(x), 100.0)

    monkeypatch.setattr(profile_stage, "job_region",
                        lambda waypoints: SimpleNamespace(epsg=28355, elevation=lambda settings: Dem()))
    work = WorkDir(tmp_path / "work")
    xy = np.column_stack([np.arange(0, 1001.0, 10.0), np.zeros(101)])
    np.savez_compressed(work.stage(route_stage.STAGE) / "route.npz", xy=xy, seg_run=np.zeros(100, np.int64),
                        epsg=28355)
    work.write_json(route_stage.STAGE, "runs.json", [{"from_m": 0.0, "to_m": 1000.0, "way_id": 1,
                                                      "tags": {"highway": "secondary", "surface": "asphalt"}}])
    work.write_json(route_stage.STAGE, route_stage.CROSSINGS, {"version": 1, "crossings": [], "unresolved": []})
    job = Job(track_id="t", waypoints=[Waypoint(lon=147.30, lat=-42.97), Waypoint(lon=147.31, lat=-42.98)])
    profile_stage.run(job, config.load(), work)
    assert work.read_json(profile_stage.STAGE, dem_age.FILE)["dem_release"] == "2026-08-07"


# -- the project DEMs over it (`tas_list.elevation`) -------------------------------------------------------------------

class FakeBase:
    """The statewide DEM of a given release: a flat plane, LiDAR nowhere."""

    resolution_m = 2.0

    def __init__(self, release):
        self.dem_date = release
        self.attributions = (dem.attribution(release),)

    def load_corridor(self, xy, m):
        return 1

    def sample(self, x, y):
        return np.full(np.shape(x), 100.0)

    def lidar_mask(self, xy):
        return np.zeros(len(np.asarray(xy).reshape(-1, 2)), dtype=bool)

    def surveys(self, xy, *, around=None):
        return [[] for _ in np.asarray(xy).reshape(-1, 2)]


def _project(root, name, x0, x1, offset=1.0):
    folder = root / name
    for tx in np.arange(x0, x1, 500):
        path = folder / f"t_{int(tx)}.tif"
        path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(path, "w", driver="GTiff", width=500, height=500, count=1, dtype="float32",
                           crs="EPSG:28355", transform=from_origin(tx, 5251000.0, 1.0, 1.0), nodata=-9999.0) as ds:
            ds.write(np.full((1, 500, 500), 100.0 + offset, dtype="float32"))


def test_projects_rank_against_the_survey_the_newer_release_holds(tmp_path, monkeypatch):
    """Kingborough 2022's own 1 m DEM is still used over the 2026 release, which holds the same survey at 2 m; Hobart
    City 2023/24, denser, beats it where the 2026 release holds that, and not over the 2021 release, which doesn't."""
    root = tmp_path / "lidar"
    _project(root, "Kingborough 2022", 500000.0, 502000.0)
    features = [feature("Kingborough 2022", (2022, 2, 24), (500000, 5250000, 502000, 5251000)),
                feature("Hobart City 2023/24", (2024, 2, 17), (501000, 5250000, 502000, 5251000), ppm="10 pls/m²")]
    monkeypatch.setattr(el.lidar_index, "projects", lambda *a, **k: features)
    xy = np.column_stack([np.arange(500100.0, 501901.0, 1.0), np.full(1801, 5250750.0)])

    old = el.TasElevation(FakeBase(dem.DEM_DATE), root, tmp_path / "cache", user_agent="t")
    old.load_corridor(xy, 50.0)
    new = el.TasElevation(FakeBase(RELEASE_2026), root, tmp_path / "cache", user_agent="t")
    new.load_corridor(xy, 50.0)  # the same road and folder, on the same cache: decided again, not reused

    assert [e["name"] for e in old.ranking()] == ["Kingborough 2022"] and old.ranking()[0]["below_dem"] == []
    assert [e["name"] for e in new.ranking()] == ["Kingborough 2022"]
    assert new.ranking()[0]["below_dem"] == ["Hobart City 2023/24"]
    assert (old.decision["dem_release"], new.decision["dem_release"]) == ("2021-08-14", "2026-08-07")
    assert len(list((tmp_path / "cache" / "tas_lidar" / "decisions").glob("*.json"))) == 2

    x = xy[:, 0]
    d_old, d_new = old.sample(x, xy[:, 1]) - 100.0, new.sample(x, xy[:, 1]) - 100.0
    assert d_old == pytest.approx(1.0, abs=1e-3)  # the project all along
    assert d_new[x < 500950] == pytest.approx(1.0, abs=1e-3)  # the project, finer than the release's copy of it
    assert d_new[x > 501000] == pytest.approx(0.0, abs=1e-3)  # the release, holding the denser survey
    names = [st["source"] for st in new.along(xy)["stretches"]]
    assert names == ["Kingborough 2022", "Tasmania 2 m DEM (2026-08-07 release)"]
    assert new.attributions[0] == dem.attribution(RELEASE_2026)



def _over_2026(tmp_path, monkeypatch, features, x1=502000.0):
    """A road along a project folder ("King Island 2023", from x 500000 to `x1`, 1 m above the release) over the 2026
    release, with the index answering `features`: the wrapper, the road and the project's lift along it."""
    root = tmp_path / "lidar"
    _project(root, "King Island 2023", 500000.0, x1)
    monkeypatch.setattr(el.lidar_index, "projects", lambda *a, **k: features)
    x = np.arange(500100.0, x1 - 99.0, 1.0)
    xy = np.column_stack([x, np.full(len(x), 5250750.0)])
    new = el.TasElevation(FakeBase(RELEASE_2026), root, tmp_path / "cache", user_agent="t")
    new.load_corridor(xy, 50.0)
    return new, xy, new.sample(xy[:, 0], xy[:, 1]) - 100.0


def test_a_project_s_own_denser_area_doesn_t_outrank_it_over_the_newer_release(tmp_path, monkeypatch):
    """King Island 2023 is ranked by its sparser area (8 points a square metre), and the 2026 release holds both its
    areas at 2 m. Its own denser area (10 points) isn't a survey that beats it: its 1 m DEM is used in both. A
    different, denser survey the release holds still beats it, and a sparser one doesn't."""
    features = [feature("King Island 2023", (2023, 2, 20), (501500, 5250000, 503000, 5251000), ppm="10 pls/m²",
                        area="East"),
                feature("King Island 2023", (2025, 3, 27), (500000, 5250000, 501500, 5251000), ppm="8 pls/m²",
                        area="West"),
                feature("Climate Futures 2008", (2008, 3, 8), (502200, 5250000, 503000, 5251000), ppm="12 pls/m²"),
                feature("Rural 2019", (2019, 5, 1), (500000, 5250000, 503000, 5251000), ppm="2 pls/m²")]
    new, xy, d = _over_2026(tmp_path, monkeypatch, features, x1=503000.0)
    entry = new.ranking()[0]
    assert (entry["name"], entry["points_per_m2"]) == ("King Island 2023", 8.0)
    assert entry["below_dem"] == ["Climate Futures 2008"]
    x = xy[:, 0]
    assert d[x < 502150] == pytest.approx(1.0, abs=1e-3)  # the project's 1 m DEM in both its areas
    assert d[x > 502200] == pytest.approx(0.0, abs=1e-3)  # the release, holding the denser survey
    names = [st["source"] for st in new.along(xy)["stretches"]]
    assert names == ["King Island 2023", "Tasmania 2 m DEM (2026-08-07 release)"]


def test_a_project_s_areas_without_an_area_name_don_t_mask_all_of_it(tmp_path, monkeypatch):
    """Areas the index doesn't name share their project's name as a label. The project's own unnamed denser area
    doesn't mask the whole project, and of another project's unnamed areas only the one that beats it does."""
    features = [feature("King Island 2023", (2023, 2, 20), (501000, 5250000, 502000, 5251000), ppm="10 pls/m²"),
                feature("King Island 2023", (2025, 3, 27), (500000, 5250000, 502000, 5251000), ppm="8 pls/m²")]
    new, xy, d = _over_2026(tmp_path, monkeypatch, features)
    assert new.ranking()[0]["below_dem"] == []
    assert d == pytest.approx(1.0, abs=1e-3)  # the project all along

    features = [feature("King Island 2023", (2025, 3, 27), (500000, 5250000, 502000, 5251000), ppm="8 pls/m²"),
                feature("Climate Futures 2008", (2008, 3, 8), (501200, 5250000, 502000, 5251000), ppm="12 pls/m²"),
                feature("Climate Futures 2008", (2008, 3, 8), (500000, 5250000, 501200, 5251000), ppm="2 pls/m²")]
    new, xy, d = _over_2026(tmp_path / "other", monkeypatch, features)
    assert new.ranking()[0]["below_dem"] == ["Climate Futures 2008"]
    x = xy[:, 0]
    assert d[x < 501150] == pytest.approx(1.0, abs=1e-3)  # the project, over the sparser area
    assert d[x > 501200] == pytest.approx(0.0, abs=1e-3)  # the release, over the denser one


# -- the credit --------------------------------------------------------------------------------------------------------

def test_the_credit_is_cc_by_4_0_in_nre_tas_s_words_and_names_the_release():
    assert dem.attribution(RELEASE_2026).line() == (
        "Tasmania 2 m DEM (2026-08-07 release): © State of Tasmania, CC BY 4.0 "
        f"(https://creativecommons.org/licenses/by/4.0/). {NRE}")
    assert TAS_DEM.line() == ("Tasmania 2 m DEM: © State of Tasmania, CC BY 4.0 "
                              f"(https://creativecommons.org/licenses/by/4.0/). {NRE}")
    assert "3.0" not in TAS_DEM.line() and ".." not in dem.attribution(RELEASE_2026).line()


def test_the_release_s_credit_takes_the_place_of_the_region_s_undated_one(tmp_path):
    from dataclasses import asdict

    region = SimpleNamespace(attributions=(OSM, TAS_DEM))
    work = WorkDir(tmp_path / "work")
    work.write_json(profile_stage.STAGE, "attributions.json", [asdict(dem.attribution(RELEASE_2026))])
    assert track_stage._attributions(region, work) == [OSM, dem.attribution(RELEASE_2026)]
    # Without a profile stage that named it, the undated line stays.
    assert track_stage._attributions(region, WorkDir(tmp_path / "other")) == [OSM, TAS_DEM]
    track_stage._write_attribution(tmp_path, track_stage._attributions(region, work), "Summerleas Road")
    text = (tmp_path / "ATTRIBUTION.txt").read_text(encoding="utf-8")
    assert text.count("Tasmania 2 m DEM") == 1 and "Tasmania 2 m DEM (2026-08-07 release)" in text
