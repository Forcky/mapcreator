"""Tasmania's newer LiDAR project DEMs (`providers.tas_list.lidar_projects`) and the most accurate source per place
over the statewide DEM (`providers.tas_list.elevation.TasElevation`): the tile folders, the ranking, the seams, the
decisions kept in the cache, and what the wrapper tells the profile stage (fine stretches, surveys, credits)."""

import datetime as dt
import json

import httpx
import numpy as np
import pytest
import rasterio
from pyproj import CRS, Transformer
from rasterio.transform import from_origin

from mapcreator.providers.tas_list import elevation as el
from mapcreator.providers.tas_list import lidar_index
from mapcreator.providers.tas_list import lidar_projects as lp

DEM_DATE = dt.date(2021, 8, 14)
Y = 5250500.0  # the test road runs east along this northing


def plane(x, y):
    """Exact under bilinear sampling, so any error is the reader's."""
    return 100.0 + 0.01 * (np.asarray(x, float) - 500000) + 0.02 * (np.asarray(y, float) - 5250000)


def write_tif(path, x0, y_top, n, *, res=1.0, offset=1.0, epsg=28355, hole=None):
    """An n x n tile of the plane raised by `offset`, its top-left corner at (x0, y_top); NaN (no data) in `hole`
    (x0, y0, x1, y1). Cells of a tile in another CRS hold the plane at their place on the GDA94 grid."""
    xs = x0 + (np.arange(n) + 0.5) * res
    ys = y_top - (np.arange(n) + 0.5) * res
    gx, gy = np.meshgrid(xs, ys)
    if epsg != 28355:
        gx, gy = Transformer.from_crs(epsg, 28355, always_xy=True).transform(gx, gy)
    a = (plane(gx, gy) + offset).astype(np.float32)
    if hole is not None:
        a[(gx >= hole[0]) & (gx <= hole[2]) & (gy >= hole[1]) & (gy <= hole[3])] = -9999.0
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", width=n, height=n, count=1, dtype="float32", crs=f"EPSG:{epsg}",
                       transform=from_origin(x0, y_top, res, res), nodata=-9999.0) as ds:
        ds.write(a[None])


def write_asc(path, x0, y_top, n, *, res=1.0, offset=1.0, prj=True):
    """The same as an ESRI ASCII grid, as ELVIS delivers some projects, with its .prj beside it."""
    xs = x0 + (np.arange(n) + 0.5) * res
    ys = y_top - (np.arange(n) + 0.5) * res
    gx, gy = np.meshgrid(xs, ys)
    a = plane(gx, gy) + offset
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = "\n".join(" ".join(f"{v:.4f}" for v in row) for row in a)
    path.write_text(f"ncols {n}\nnrows {n}\nxllcorner {x0}\nyllcorner {y_top - n * res}\ncellsize {res}\n"
                    f"NODATA_value -9999\n{rows}\n", encoding="ascii")
    if prj:
        path.with_suffix(".prj").write_text(CRS.from_epsg(28355).to_wkt("WKT1_ESRI"), encoding="ascii")


def project(root, name, *, x0=500000.0, x1=501000.0, y0=5250000.0, y1=5251000.0, tile=500, offset=1.0,
            sidecar=None, **kw):
    """A project folder of tif tiles over the box."""
    folder = root / name
    for tx in np.arange(x0, x1, tile):
        for ty in np.arange(y1, y0, -tile):
            write_tif(folder / "tiles" / f"t_{int(tx)}_{int(ty)}.tif", tx, ty, tile, offset=offset, **kw)
    if sidecar is not None:
        (folder / lp.SIDECAR).write_text(json.dumps(sidecar), encoding="utf-8")
    return folder


class FakeBase:
    """The statewide DEM: the plane itself, LiDAR nowhere, and the surveys it's told."""

    resolution_m = 2.0
    dem_date = DEM_DATE

    def __init__(self, surveys=()):
        self._surveys = list(surveys)

    def load_corridor(self, xy, m):
        return 1

    def sample(self, x, y):
        return plane(x, y)

    def lidar_mask(self, xy):
        return np.zeros(len(np.asarray(xy).reshape(-1, 2)), dtype=bool)

    def surveys(self, xy, *, around=None):
        return [[dict(v) for v in self._surveys] for _ in np.asarray(xy).reshape(-1, 2)]


def ms(y, m, d):
    return dt.datetime(y, m, d, tzinfo=dt.UTC).timestamp() * 1000


def square(x0, y0, x1, y1):  # clockwise, as Esri writes outer rings
    return [[x0, y0], [x0, y1], [x1, y1], [x1, y0], [x0, y0]]


def feature(name, done, box, ppm="4 pls/m²", acc="≤ 0.30m (95%)"):
    return {"attributes": {"PROJ_NAME": name, "COMPLETED": ms(*done), "PPM": ppm, "VER_ACC": acc},
            "geometry": {"rings": [square(*box)]}}


@pytest.fixture
def index(monkeypatch):
    """theLIST's LiDAR index, answering with `index.features`; `index.down = True` makes it fail."""

    class Index:
        features: list = []
        down = False
        calls = 0

    def fake_get(url, params=None, **kw):
        Index.calls += 1
        if Index.down:
            raise httpx.ConnectError("index down")
        return httpx.Response(200, json={"features": Index.features}, request=httpx.Request("GET", url))

    monkeypatch.setattr(lidar_index.httpx, "get", fake_get)
    monkeypatch.setattr(lidar_index.time, "sleep", lambda s: None)
    return Index


def road(x0=500200.0, x1=501800.0):
    x = np.arange(x0, x1 + 0.5, 1.0)
    return np.column_stack([x, np.full(len(x), Y)])


def wrapper(tmp_path, root, base=None):
    return el.TasElevation(base or FakeBase(), root, tmp_path / "cache", user_agent="t")


# -- the tile folders --------------------------------------------------------------------------------------------------

def test_a_folder_of_tif_and_asc_tiles_is_read_as_one_raster(tmp_path, monkeypatch):
    folder = project(tmp_path / "lidar", "Kingborough 2022", x1=500500.0)  # two tif tiles, one above the other
    write_asc(folder / "asc" / "east.asc", 500500.0, 5250750.0, 500)  # and an ASC beside them (its .prj too)
    m = lp.TileMosaic(folder, tmp_path / "cache")
    assert (m.epsg, m.res_x, m.width, m.height, m.skipped) == (28355, 1.0, 1000, 1000, {})
    xy = road(500010.0, 500990.0)
    m.load_corridor(xy, 30.0)
    assert m.sample(xy[:, 0], xy[:, 1]) == pytest.approx(plane(xy[:, 0], xy[:, 1]) + 1.0, abs=1e-3)
    # Again from the cache: the scan and the blocks, without opening a tile.
    monkeypatch.setattr(lp.rasterio, "open", lambda *a, **k: pytest.fail("read a cached tile"))
    again = lp.TileMosaic(folder, tmp_path / "cache")
    again.load_corridor(xy, 30.0)
    assert again.sample(xy[:, 0], xy[:, 1]) == pytest.approx(plane(xy[:, 0], xy[:, 1]) + 1.0, abs=1e-3)


def test_tiles_off_the_grid_or_without_a_crs_are_left_out_and_listed(tmp_path):
    folder = project(tmp_path / "lidar", "P", x1=500500.0, y0=5250500.0)
    write_tif(folder / "coarse.tif", 500500.0, 5251000.0, 250, res=2.0)  # another cell size
    write_tif(folder / "shifted.tif", 500600.3, 5251000.0, 100)  # a third of a cell off
    write_asc(folder / "bare.asc", 500700.0, 5251000.0, 100, prj=False)  # no .prj
    m = lp.TileMosaic(folder, tmp_path / "cache")
    assert set(m.skipped) == {"coarse.tif", "shifted.tif", "bare.asc"} and len(m.tiles) == 1
    assert "source.json" in m.skipped["bare.asc"]
    (tmp_path / "empty").mkdir()
    with pytest.raises(lp.NoTiles):
        lp.TileMosaic(tmp_path / "empty", tmp_path / "cache")


def test_a_gda2020_project_is_moved_onto_the_gda94_grid(tmp_path):
    """Newer projects are on MGA2020 (EPSG:7855), about 1.5 m from the grid builds work on."""
    folder = tmp_path / "lidar" / "Hobart City 2023-24"
    write_tif(folder / "t.tif", 500000.0, 5251000.0, 600, epsg=7855)
    m = lp.TileMosaic(folder, tmp_path / "cache")
    assert m.epsg == 7855 and m.to_raster is not None
    xy = road(500100.0, 500500.0)
    m.load_corridor(xy, 20.0)
    assert m.sample(xy[:, 0], xy[:, 1]) == pytest.approx(plane(xy[:, 0], xy[:, 1]) + 1.0, abs=2e-3)
    shift = np.hypot(*np.subtract(m.footprint().bounds[:2], (500000.0, 5250400.0)))
    assert 1.0 < shift < 2.0  # the footprint is on the GDA94 grid


def test_quality_is_read_from_the_index_text():
    assert lidar_index.density("10 pls/m²") == 10.0 and lidar_index.density(None) is None
    assert lidar_index.vertical_95("≤ 0.30m (95%)") == 0.30
    assert lidar_index.vertical_95("≤ 0.15m (68%)") == pytest.approx(0.294)  # one standard error, scaled to 95%
    assert lidar_index.vertical_95("≤ 0.13m (67%)") == pytest.approx(0.255)
    assert lidar_index.vertical_95("") is None
    assert lidar_index.normalise("Hobart City 2023/24") == lidar_index.normalise("hobart-city-2023-24")
    rows = [feature("King Island 2023", (2023, 2, 20), (0, 0, 1, 1), ppm="10 pls/m²"),
            feature("King Island 2023", (2025, 3, 27), (0, 0, 1, 1), ppm="8 pls/m²")]
    assert lidar_index.survey_quality(rows, "king island 2023") == {
        "name": "King Island 2023", "completed": "2025-03-27", "points_per_m2": 8.0, "vertical_95_m": 0.3}
    assert lidar_index.survey_quality(rows, "Elsewhere 2020") is None


# -- the ranking -------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize(("a", "b", "first"), [
    # Accuracy first, whatever the dates.
    ({"vertical_95_m": 0.15, "points_per_m2": 8, "completed": "2023-04-23"},
     {"vertical_95_m": 0.30, "points_per_m2": 10, "completed": "2026-03-06"}, "a"),
    # Then density, even when older.
    ({"vertical_95_m": 0.30, "points_per_m2": 4, "completed": "2026-02-15"},
     {"vertical_95_m": 0.30, "points_per_m2": 10, "completed": "2024-02-17"}, "b"),
    # The date only breaks a tie.
    ({"vertical_95_m": 0.30, "points_per_m2": 10, "completed": "2024-02-17"},
     {"vertical_95_m": 0.30, "points_per_m2": 10, "completed": "2026-03-06"}, "b"),
    # One accuracy class stated two ways ("≤ 0.15m (68%)" is 0.29 m at 95%): density decides. Mount Wellington 2011
    # against Kingborough 2022, over Kingston.
    ({"vertical_95_m": lidar_index.vertical_95("≤ 0.15m (68%)"), "points_per_m2": 1, "completed": "2011-01-27"},
     {"vertical_95_m": lidar_index.vertical_95("≤ 0.30m (95%)"), "points_per_m2": 4, "completed": "2022-02-23"}, "b"),
    # A source that states nothing is below one that does.
    ({"completed": "2026-03-06", "points_per_m2": 10},
     {"vertical_95_m": 0.30, "points_per_m2": 2, "completed": "2008-03-08"}, "b"),
])
def test_sources_rank_by_accuracy_then_density_and_only_then_date(a, b, first):
    ka, kb = el.rank_key(a, 1.0), el.rank_key(b, 1.0)
    assert (ka < kb) == (first == "a")


def test_the_better_of_two_overlapping_projects_is_on_top_wherever_they_overlap(tmp_path, index):
    root = tmp_path / "lidar"
    project(root, "Greater Hobart 2026", offset=1.0)  # newer, but sparser
    project(root, "Hobart City 2023-24", offset=2.0)
    index.features = [feature("Greater Hobart 2026", (2026, 3, 1), (500000, 5250000, 501000, 5251000),
                              ppm="4 pls/m²"),
                      feature("Hobart City 2023/24", (2024, 2, 17), (500000, 5250000, 501000, 5251000),
                              ppm="10 pls/m²")]
    dem = wrapper(tmp_path, root)
    xy = road(500100.0, 500900.0)
    dem.load_corridor(xy, 50.0)
    assert [e["name"] for e in dem.ranking()] == ["Hobart City 2023/24", "Greater Hobart 2026"]
    assert dem.ranking()[0]["metadata"] == "theLIST LiDAR index"
    mid = xy[200:600]
    assert dem.sample(mid[:, 0], mid[:, 1]) == pytest.approx(plane(mid[:, 0], mid[:, 1]) + 2.0, abs=1e-3)


def test_a_project_is_not_used_where_the_statewide_dem_holds_a_more_accurate_survey(tmp_path, index):
    root = tmp_path / "lidar"
    project(root, "Strahan 2023-24", x1=502000.0)
    index.features = [feature("Strahan 2023/24", (2024, 2, 11), (500000, 5250000, 502000, 5251000), ppm="3 pls/m²"),
                      # An older survey the statewide DEM holds, denser, over the east half.
                      feature("Climate Futures 2008", (2008, 3, 8), (501000, 5250000, 502000, 5251000))]
    dem = wrapper(tmp_path, root)
    xy = road(500100.0, 501900.0)
    dem.load_corridor(xy, 50.0)
    assert dem.ranking()[0]["below_dem"] == ["Climate Futures 2008"]
    z = dem.sample(xy[:, 0], xy[:, 1]) - plane(xy[:, 0], xy[:, 1])
    s = xy[:, 0]
    assert z[s < 500950] == pytest.approx(1.0, abs=1e-3)  # the project
    assert z[s > 501000] == pytest.approx(0.0, abs=1e-3)  # the statewide DEM, inside the better survey
    assert np.abs(np.diff(z)).max() < 0.06  # feathered on the project's side of the line


def test_a_project_the_index_doesn_t_list_needs_a_source_json(tmp_path, index):
    root = tmp_path / "lidar"
    project(root, "Mystery 2025")
    project(root, "Synthetic 2025", x0=501000.0, x1=502000.0,
            sidecar={"completed": "2025-06-30", "points_per_m2": 20, "vertical_95_m": 0.1})
    index.features = []
    dem = wrapper(tmp_path, root)
    dem.load_corridor(road(), 50.0)
    assert [e["name"] for e in dem.ranking()] == ["Synthetic 2025"]
    assert dem.ranking()[0]["metadata"] == "source.json"
    assert "not in theLIST's LiDAR index" in dem.decision["skipped"]["Mystery 2025"]


# -- the seams ---------------------------------------------------------------------------------------------------------

def test_a_project_s_edge_is_feathered_with_no_step(tmp_path, index):
    root = tmp_path / "lidar"
    project(root, "Kingborough 2022")  # +1 m over x 500000-501000
    index.features = [feature("Kingborough 2022", (2022, 2, 23), (500000, 5250000, 501000, 5251000))]
    dem = wrapper(tmp_path, root)
    xy = road()
    dem.load_corridor(xy, 100.0)
    x = xy[:, 0]
    d = dem.sample(x, xy[:, 1]) - plane(x, xy[:, 1])
    assert d[x <= 501000 - el.FEATHER_M - 2] == pytest.approx(1.0, abs=1e-3)  # wholly the project
    assert d[x >= 501000] == pytest.approx(0.0, abs=1e-9)  # wholly the statewide DEM
    blend = (d > 1e-3) & (d < 1 - 1e-3)  # the tiles are float32: a few 1e-5 m off the plane
    assert el.FEATHER_M - 2 <= blend.sum() <= el.FEATHER_M + 2  # one feather wide
    assert np.abs(np.diff(d)).max() < 1.6 / el.FEATHER_M  # smoothstep's steepest is 1.5 / width
    assert np.all(np.diff(d[x > 500900]) <= 1e-5)  # and it only falls
    seams = dem.along(xy)
    assert [st["source"] for st in seams["stretches"]] == ["Kingborough 2022", "Tasmania 2 m DEM (2021-08-14 release)"]
    (seam,) = seams["seams"]
    assert seam["from"] == "Kingborough 2022" and 500955 - 500200 <= seam["at_m"] <= 501000 - 500200
    assert seam["blend_to_m"] - seam["blend_from_m"] == pytest.approx(el.FEATHER_M, abs=3)
    assert seams["feather_m"] == el.FEATHER_M and sum(seams["share_m"].values()) == pytest.approx(1600, abs=2)


def test_a_hole_in_a_project_s_data_is_filled_from_the_statewide_dem_smoothly(tmp_path, index):
    root = tmp_path / "lidar"
    project(root, "Kingborough 2022", hole=(500480, 5250400, 500520, 5250600))
    index.features = [feature("Kingborough 2022", (2022, 2, 23), (500000, 5250000, 501000, 5251000))]
    dem = wrapper(tmp_path, root)
    xy = road(500200.0, 500800.0)
    dem.load_corridor(xy, 100.0)
    d = dem.sample(xy[:, 0], xy[:, 1]) - plane(xy[:, 0], xy[:, 1])
    assert np.isfinite(d).all()
    assert d[(xy[:, 0] > 500482) & (xy[:, 0] < 500518)] == pytest.approx(0.0, abs=1e-9)
    assert np.abs(np.diff(d)).max() < 1.6 / el.FEATHER_M


def test_a_point_s_height_is_the_same_whatever_corridor_a_stage_loaded(tmp_path, index):
    """The weights at a point depend only on the data near it, not on how far a stage reads."""
    root = tmp_path / "lidar"
    project(root, "Kingborough 2022", hole=(500600, 5250450, 500640, 5250550))
    index.features = [feature("Kingborough 2022", (2022, 2, 23), (500000, 5250000, 501000, 5251000))]
    xy = road()
    narrow, wide = wrapper(tmp_path, root), wrapper(tmp_path, root)
    narrow.load_corridor(xy, 10.0)
    wide.load_corridor(xy, 800.0)
    pts = xy + np.array([0.3, 4.7])
    assert narrow.sample(pts[:, 0], pts[:, 1]) == pytest.approx(wide.sample(pts[:, 0], pts[:, 1]), abs=1e-9)
    grid = np.meshgrid(np.arange(500200.0, 500900, 7.3), np.arange(Y - 5, Y + 5, 2.1))
    assert narrow.sample(*grid).shape == grid[0].shape


# -- the decision ------------------------------------------------------------------------------------------------------

def test_every_stage_of_a_build_ranks_the_same_and_a_vanished_project_fails_it(tmp_path, index):
    root = tmp_path / "lidar"
    project(root, "Kingborough 2022")
    index.features = [feature("Kingborough 2022", (2022, 2, 23), (500000, 5250000, 501000, 5251000))]
    xy = road()
    first = wrapper(tmp_path, root)
    first.load_corridor(xy, 100.0)  # the profile stage decides
    asked = index.calls
    index.down = True  # a later stage, with the index now unreachable: it builds on the same ranking
    later = wrapper(tmp_path, root)
    later.load_corridor(xy, 100.0)
    assert later.ranking() == first.ranking() and index.calls == asked
    assert later.sample(xy[:, 0], xy[:, 1]) == pytest.approx(first.sample(xy[:, 0], xy[:, 1]), abs=1e-12)
    # A folder taken away part way through a build: that stage fails rather than build on another model.
    import shutil

    shutil.rmtree(root / "Kingborough 2022")
    project(root, "Other 2025", sidecar={"completed": "2025-01-01", "vertical_95_m": 0.3})
    with pytest.raises(RuntimeError, match="now missing"):
        wrapper(tmp_path, root)._apply(first.decision)


def test_without_the_index_a_listed_project_can_t_be_ranked_and_isn_t_used(tmp_path, index):
    root = tmp_path / "lidar"
    project(root, "Kingborough 2022")
    index.down = True
    dem = wrapper(tmp_path, root)
    xy = road()
    dem.load_corridor(xy, 100.0)
    assert dem.ranking() == [] and "unavailable" in dem.decision["skipped"]["Kingborough 2022"]
    assert dem.sample(xy[:, 0], xy[:, 1]) == pytest.approx(plane(xy[:, 0], xy[:, 1]))


# -- what the profile stage hears --------------------------------------------------------------------------------------

def test_a_stretch_on_a_project_dem_counts_as_lidar_and_its_survey_as_held(tmp_path, index):
    root = tmp_path / "lidar"
    project(root, "Kingborough 2022")
    project(root, "Greater Hobart 2026", x0=500000.0, x1=502000.0, offset=0.5)  # on hand, but outranked
    index.features = [feature("Kingborough 2022", (2022, 2, 23), (500000, 5250000, 501000, 5251000),
                              ppm="10 pls/m²"),
                      feature("Greater Hobart 2026", (2026, 3, 1), (500000, 5250000, 502000, 5251000)),
                      feature("Mount Wellington 2011", (2011, 1, 28), (500000, 5250000, 501000, 5251000))]
    base = FakeBase(surveys=[{"name": "Mount Wellington 2011", "completed": "2011-01-28", "in_dem": True},
                             {"name": "Kingborough 2022", "completed": "2022-02-23", "in_dem": False},
                             {"name": "Greater Hobart 2026", "completed": "2026-03-01", "in_dem": False},
                             {"name": "Future 2027", "completed": "2027-03-01", "in_dem": False}])
    dem = wrapper(tmp_path, root, base)
    xy = road(500200.0, 502500.0)
    dem.load_corridor(xy, 100.0)
    assert [e["name"] for e in dem.ranking()] == ["Kingborough 2022", "Greater Hobart 2026"]
    mask = dem.lidar_mask(xy)
    assert mask[xy[:, 0] < 500900].all() and mask[(xy[:, 0] > 501100) & (xy[:, 0] < 501900)].all()
    assert not mask[xy[:, 0] > 502100].any()  # the statewide DEM's coarse model
    on_kb, on_gh, off = dem.surveys([[500500.0, Y], [501500.0, Y], [502300.0, Y]], around=xy)
    held = {v["name"]: v for v in on_kb}
    assert held["Mount Wellington 2011"]["in_dem"] and held["Kingborough 2022"]["in_dem"]
    assert not held["Greater Hobart 2026"]["in_dem"] and held["Greater Hobart 2026"]["on_hand"]
    assert not held["Future 2027"]["in_dem"] and "on_hand" not in held["Future 2027"]
    assert all(v["in_dem"] for v in on_gh if v["completed"] <= "2026-03-01")
    assert [v["in_dem"] for v in off] == [True, False, False, False]  # as the statewide DEM says


def test_each_project_near_the_road_is_credited_and_one_far_off_isn_t(tmp_path, index):
    root = tmp_path / "lidar"
    project(root, "Kingborough 2022")
    project(root, "Launceston 2024", x0=510000.0, x1=510500.0, y0=5260000.0, y1=5260500.0)
    index.features = [feature("Kingborough 2022", (2022, 2, 23), (500000, 5250000, 501000, 5251000)),
                      feature("Launceston 2024", (2024, 11, 21), (510000, 5260000, 510500, 5260500),
                              ppm="10 pls/m²")]
    dem = wrapper(tmp_path, root)
    dem.load_corridor(road(), 800.0)
    lines = [a.line() for a in dem.attributions]
    assert lines[0].startswith("Tasmania 2 m DEM (2021-08-14 release): © State of Tasmania, CC BY 4.0 ")
    assert lines[0].endswith("Tracks derived from LiDAR data from the Department of Natural Resources and Environment "
                             "Tasmania, © State of Tasmania.")
    assert lines[1:] == ["Kingborough 2022 LiDAR DEM: © State of Tasmania, CC BY 4.0 "
                         "(https://creativecommons.org/licenses/by/4.0/)"]


def test_with_no_project_near_the_road_the_wrapper_is_the_statewide_dem(tmp_path, index):
    root = tmp_path / "lidar"
    project(root, "Launceston 2024", x0=510000.0, x1=510500.0, y0=5260000.0, y1=5260500.0)
    index.features = [feature("Launceston 2024", (2024, 11, 21), (510000, 5260000, 510500, 5260500))]
    dem = wrapper(tmp_path, root)
    xy = road()
    dem.load_corridor(xy, 800.0)
    assert dem.sample(xy[:, 0], xy[:, 1]) == pytest.approx(plane(xy[:, 0], xy[:, 1]), abs=1e-12)
    assert len(dem.attributions) == 1
    assert dem.along(xy)["seams"] == []
