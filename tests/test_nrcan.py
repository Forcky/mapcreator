"""Canada's heights (`providers.nrcan`): the mosaic's squares and its blocks, from small files made here."""

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window

from mapcreator.providers.ga.dem_5m import NationalElevation
from mapcreator.providers.nrcan import heights


@pytest.mark.parametrize("east,north,name", [(1_000_000.5, -500_000.5, "8_1"), (2_499_999.0, 0.5, "10_3"), (-2_500_000.0, 499_999.0, "1_3"),
                                             (-1_950_000.0, 520_000.0, "2_4")])
def test_a_place_s_square_is_the_one_the_bucket_names(east, north, name):
    assert heights.square_name(east, north) == name


def _square(path, name, west, north, col, row, values, metres=1):
    """A square's file, empty but for `values` with their first cell at `col`, `row`."""
    with rasterio.open(path / f"{name}-mosaic-{metres}m-dtm.tif", "w", driver="GTiff", width=heights.SQUARE_M // metres,
                       height=heights.SQUARE_M // metres, count=1,
                       dtype="float32", crs="EPSG:3979", transform=from_origin(west, north, metres, metres), nodata=-32767.0, tiled=True,
                       blockxsize=4096, blockysize=4096, compress="lzw", SPARSE_OK=True) as ds:
        ds.write(np.asarray(values, "float32"), 1, window=Window(col, row, values.shape[1], values.shape[0]))


def test_a_road_across_two_squares_has_heights_on_both_and_none_where_nothing_flew(tmp_path):
    # The two squares either side of 1,000,000 m east, just south of 0 m north.
    down = np.arange(300.0)[:, None] * 0.1
    _square(tmp_path, "7_2", 500_000, 0, heights.SQUARE_M - 200, 0, 100.0 + down + np.zeros(200))
    _square(tmp_path, "8_2", 1_000_000, 0, 0, 0, np.where(np.arange(200) < 100, 100.0 + down, -32767.0))
    found = heights.Mosaic(tmp_path / "cache", heights.EPSG, at=str(tmp_path))
    line = np.array([[999_850.0, -100.0], [1_000_150.0, -100.0]])
    found.load_corridor(line, 20.0)
    x = np.array([999_900.0, 999_999.9, 1_000_000.1, 1_000_090.0, 1_000_120.0])
    got = found.sample(x, np.full(5, -100.0))
    assert got[:4] == pytest.approx(100.0 + 9.95, abs=0.01) and np.isnan(got[4])


def test_a_square_there_s_no_file_of_is_no_data_and_is_asked_for_once(tmp_path, monkeypatch):
    found = heights.Mosaic(tmp_path / "cache", heights.EPSG, at=str(tmp_path))
    asked = []
    opened = rasterio.open
    monkeypatch.setattr(heights.rasterio, "open", lambda name, *a, **kw: asked.append(name) or opened(name, *a, **kw))
    assert np.isnan(found._fetch((0, 0))).all() and np.isnan(found._fetch((1, 0))).all()
    assert len(asked) == 1 and asked[0].endswith("1_10-mosaic-1m-dtm.tif")


def test_a_gap_at_1_m_is_filled_at_2_m_and_what_neither_has_is_the_30_m_model_s(tmp_path):
    one, two = tmp_path / "one", tmp_path / "two"
    one.mkdir(), two.mkdir()
    # 1 m to 400 m along, 2 m to 700 m, and the last 300 m on no survey.
    along = np.arange(1000.0)[None, :] * 0.05 + np.zeros((200, 1))
    _square(one, "8_2", 1_000_000, 0, 0, 0, np.where(np.arange(1000) < 400, 50.0 + along, -32767.0))
    _square(two, "8_2", 1_000_000, 0, 0, 0, np.where(np.arange(500) < 350, 50.0 + along[:100, ::2], -32767.0), metres=2)

    class Model:
        resolution_m = 30.0

        def load_corridor(self, line_xy, buffer_m):
            return 0

        def sample(self, x, y):
            return 53.0 + 0.05 * (np.asarray(x) - 1_000_000)  # 3 m above the ground

    fine = heights.Lidar(tmp_path / "cache", heights.EPSG, at=(str(one), str(two)))
    dem = NationalElevation(tmp_path / "cache", heights.EPSG, fines=[fine], coarse=Model(), coarse_credit=heights.MODEL)
    x = np.arange(1_000_005.0, 1_000_995.0, 10.0)
    line = np.column_stack([x, np.full(len(x), -100.0)])
    assert fine.covers(-100.0, 45.0, -99.0, 46.0)
    dem.load_corridor(line, 30.0)
    assert dem.chosen is fine and dem.mixed_detail and 0.6 < dem.coverage < 0.75 and dem.resolution_m == 1.0
    assert (dem.lidar_mask(line) == (x < 1_000_700)).all()
    off = dem.sample(*line.T) - (50.0 + 0.05 * (x - 1_000_000))
    assert np.abs(off[x < 1_000_700]).max() < 0.08
    assert abs(off[x > 1_000_700][0]) < 1.0  # the model is moved to meet the survey at its edge


def test_both_are_credited():
    assert "Open Government Licence - Canada" in heights.SURVEY.holder and "Copernicus" in heights.MODEL.holder
    assert "liability" in heights.MODEL.note
