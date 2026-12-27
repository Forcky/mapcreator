"""The on-disk caches keep only whole, good answers."""

from dataclasses import replace

import httpx
import numpy as np
import pytest

from mapcreator import config
from mapcreator.providers import cache, patience
from mapcreator.providers.osm import overpass
from mapcreator.providers.tas_list import buildings


@pytest.fixture
def settings(tmp_path):
    return replace(config.load(), cache_dir=tmp_path / "cache")


def test_atomic_writes_leave_no_temporary_files(tmp_path):
    cache.write_json(tmp_path / "a" / "x.json", {"k": 1})
    cache.save_npy(tmp_path / "a" / "t.npy", np.arange(4))
    assert cache.read_json(tmp_path / "a" / "x.json") == {"k": 1}
    assert np.load(tmp_path / "a" / "t.npy").tolist() == [0, 1, 2, 3]
    assert sorted(p.name for p in (tmp_path / "a").iterdir()) == ["t.npy", "x.json"]


def test_a_truncated_json_entry_reads_as_missing(tmp_path):
    (tmp_path / "bad.json").write_text('{"elements": [', encoding="utf-8")
    assert cache.read_json(tmp_path / "bad.json") is None
    assert cache.read_json(tmp_path / "absent.json") is None


def test_an_arcgis_error_is_not_cached_as_no_buildings(settings, monkeypatch):
    calls = []

    def fake_get(url, params=None, **kw):
        calls.append(params["resultOffset"])
        return httpx.Response(200, json={"error": {"code": 400, "message": "Failed to execute query."}},
                              request=httpx.Request("GET", url))

    monkeypatch.setattr(buildings.httpx, "get", fake_get)
    monkeypatch.setattr(patience.time, "sleep", lambda s: None)
    with pytest.raises(buildings.ServiceError):
        buildings.footprints((500000, 5250000, 500100, 5250100), settings)
    assert len(calls) == 4  # retried
    assert not list(settings.cache_dir.rglob("*.json"))  # nothing cached


def test_the_lidar_index_keeps_only_projects_the_dem_can_hold(settings, monkeypatch):
    import datetime as dt

    import shapely

    from mapcreator.providers.tas_list import lidar_index
    from mapcreator.providers.tas_list.dem import DEM_DATE, lidar_mask

    def ms(y, m, d):
        return dt.datetime(y, m, d, tzinfo=dt.UTC).timestamp() * 1000

    def square(x0, y0, x1, y1):  # clockwise, as Esri writes outer rings
        return [[x0, y0], [x0, y1], [x1, y1], [x1, y0], [x0, y0]]

    answer = {"features": [
        {"attributes": {"PROJ_NAME": "Forestry 2014", "COMPLETED": ms(2014, 8, 30)},
         "geometry": {"rings": [square(500000, 5250000, 501000, 5251000)]}},
        {"attributes": {"PROJ_NAME": "Program 2021", "COMPLETED": ms(2021, 11, 30)},
         "geometry": {"rings": [square(501000, 5250000, 502000, 5251000)]}},
    ]}
    calls = []

    def fake_get(url, params=None, **kw):
        calls.append(params)
        return httpx.Response(200, json=answer, request=httpx.Request("GET", url))

    monkeypatch.setattr(lidar_index.httpx, "get", fake_get)
    area = lidar_index.coverage(lidar_index.projects((500000, 5250000, 502000, 5251000), settings.cache_dir, "t"),
                                DEM_DATE)
    assert shapely.contains_xy(area, 500500, 5250500) and not shapely.contains_xy(area, 501500, 5250500)
    pts = [[500500, 5250500], [500990, 5250500], [501500, 5250500]]  # inside, at the edge, too late
    assert lidar_mask(pts, settings.cache_dir, "t").tolist() == [True, False, False]
    asked = len(calls)
    assert lidar_mask(pts, settings.cache_dir, "t").tolist() == [True, False, False]
    assert len(calls) == asked  # the same box again comes from the cache


def test_the_lidar_index_s_detailed_answers_are_kept_apart_from_its_plain_ones(settings, monkeypatch):
    """A plain answer cached before density and accuracy were asked for is never read as a detailed one."""
    from mapcreator.providers.tas_list import lidar_index

    asked = []

    def fake_get(url, params=None, **kw):
        asked.append(params["outFields"])
        attrs = {"PROJ_NAME": "Kingborough 2022", "COMPLETED": 1.6456e12}
        if "PPM" in params["outFields"]:
            attrs |= {"PPM": "4 pls/m²", "VER_ACC": "≤ 0.30m (95%)"}
        return httpx.Response(200, json={"features": [{"attributes": attrs, "geometry": {"rings": []}}]},
                              request=httpx.Request("GET", url))

    monkeypatch.setattr(lidar_index.httpx, "get", fake_get)
    box = (500000, 5250000, 501000, 5251000)
    plain = lidar_index.projects(box, settings.cache_dir, "t")
    detail = lidar_index.projects(box, settings.cache_dir, "t", detail=True)
    assert "PPM" not in plain[0]["attributes"] and detail[0]["attributes"]["PPM"] == "4 pls/m²"
    assert asked == [lidar_index.FIELDS, lidar_index.DETAIL_FIELDS]
    assert lidar_index.projects(box, settings.cache_dir, "t", detail=True) == detail and len(asked) == 2
    assert {p.parent.name for p in settings.cache_dir.rglob("*.json")} == {"tas_lidar_index",
                                                                          "tas_lidar_index_detail"}


def test_a_cut_short_elevation_decision_is_made_again(tmp_path, monkeypatch):
    """`TasElevation` keeps its ranking per road; a truncated entry reads as none, and the road is ranked again."""
    import rasterio
    from rasterio.transform import from_origin

    from mapcreator.providers.tas_list import elevation

    folder = tmp_path / "lidar" / "Synthetic 2025"
    folder.mkdir(parents=True)
    with rasterio.open(folder / "t.tif", "w", driver="GTiff", width=300, height=300, count=1, dtype="float32",
                       crs="EPSG:28355", transform=from_origin(500000.0, 5250300.0, 1.0, 1.0)) as ds:
        ds.write(np.full((1, 300, 300), 5.0, dtype="float32"))
    (folder / "source.json").write_text('{"completed": "2025-06-30", "vertical_95_m": 0.1}', encoding="utf-8")

    class Base:
        resolution_m, dem_date = 2.0, elevation.dt.date(2021, 8, 14)

        def load_corridor(self, xy, m):
            return 1

        def sample(self, x, y):
            return np.zeros(np.shape(x))

    monkeypatch.setattr(elevation.lidar_index, "projects", lambda *a, **k: [])
    ranked = []
    real = elevation.TasElevation.rank
    monkeypatch.setattr(elevation.TasElevation, "rank", lambda self, near=None: ranked.append(1) or real(self, near))
    xy = np.array([[500050.0, 5250150.0], [500250.0, 5250150.0]])
    elevation.TasElevation(Base(), tmp_path / "lidar", tmp_path / "cache").load_corridor(xy, 50.0)
    elevation.TasElevation(Base(), tmp_path / "lidar", tmp_path / "cache").load_corridor(xy, 50.0)
    assert len(ranked) == 1  # the second stage read the decision
    (entry,) = (tmp_path / "cache" / "tas_lidar" / "decisions").glob("*.json")
    entry.write_text('{"version": 1, "sour', encoding="utf-8")
    again = elevation.TasElevation(Base(), tmp_path / "lidar", tmp_path / "cache")
    again.load_corridor(xy, 50.0)
    assert len(ranked) == 2 and [e["name"] for e in again.ranking()] == ["Synthetic 2025"]
    assert again.sample(np.array([500150.0]), np.array([5250150.0]))[0] == pytest.approx(5.0)


def test_an_overpass_answer_with_a_remark_is_used_but_not_kept(settings, monkeypatch):
    answers = [{"elements": [], "remark": "runtime error: Query timed out"}, {"elements": [{"type": "node"}]}]
    monkeypatch.setattr(overpass, "_post", lambda query, s: answers.pop(0))
    assert overpass.fetch("q", settings)["remark"]
    assert overpass.fetch("q", settings) == {"elements": [{"type": "node"}]}  # asked again, then kept
    assert overpass.fetch("q", settings) == {"elements": [{"type": "node"}]}
