"""The Netherlands' heights (`providers.ahn`): the survey's sheets as one raster, and its gaps over water filled in."""

import json
import os
import types

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window

from mapcreator.providers.ahn import ground

SHEET_CELLS = (12_500, 10_000)  # rows and columns of a sheet's file
NO_DATA = 3.4028234663852886e38


def _sheet(folder, name, column, row, values, at_row=0, at_column=0):
    """A sheet's file, empty but for `values` (0.5 m cells) from `at_row`, `at_column`."""
    west, north = ground.WEST + column * ground.SHEET_M[0], ground.NORTH - row * ground.SHEET_M[1]
    with rasterio.open(folder / f"{name}.tif", "w", driver="GTiff", height=SHEET_CELLS[0], width=SHEET_CELLS[1], count=1,
                       dtype="float32", crs="EPSG:28992", transform=from_origin(west, north, 0.5, 0.5), nodata=NO_DATA, tiled=True,
                       blockxsize=512, blockysize=512, compress="deflate", SPARSE_OK=True) as ds:
        ds.write(np.asarray(values, "float32"), 1, window=Window(at_column, at_row, values.shape[1], values.shape[0]))
    return west, north


class _Sea:
    """Stands in for Copernicus."""

    def load_corridor(self, line_xy, buffer_m):
        return 0

    def sample(self, x, y):
        return np.full(len(x), -0.4)


def test_two_sheets_are_one_ground_and_there_s_none_where_no_sheet_is(tmp_path):
    slope = 5.0 + 0.01 * np.arange(1000)[:, None] + np.zeros(400)
    _sheet(tmp_path, "west", 20, 30, slope, at_column=SHEET_CELLS[1] - 400)
    west, north = _sheet(tmp_path, "east", 21, 30, slope[:, :200])
    g = ground.Ground(tmp_path / "cache", ground.EPSG, at=str(tmp_path), names={"20_30": "west", "21_30": "east"})
    assert g.covers(5.0, 52.0, 5.1, 52.1) and not g.covers(8.0, 52.0, 8.1, 52.1)
    g.load_corridor(np.array([[west - 150.0, north - 100.0], [west + 150.0, north - 100.0]]), 120.0)
    got = g.sample(np.array([west - 100.0, west - 0.1, west + 0.1, west + 90.0, west + 140.0]), np.full(5, north - 100.0))
    assert got[:4] == pytest.approx(5.0 + 0.01 * 199.5, abs=0.02)
    assert np.isnan(got[4])  # the survey saw no ground
    assert np.isnan(g.sample(np.array([west]), np.array([north + 50.0]))).all()  # no sheet to the north


def test_a_canal_lies_between_its_banks_and_wide_water_is_the_other_model_s(tmp_path):
    # Banks at 1.0 and 1.4 m either side of a canal 40 m wide, across the edge between two of the 5 m grid's blocks.
    rows, columns = 2600, 2 * (1250 + 1100)
    land = np.full((rows, columns), NO_DATA)
    edge = 2 * 1250
    land[:, edge - 240:edge - 40], land[:, edge + 40:edge + 240] = 1.0, 1.4
    west, north = _sheet(tmp_path, "a", 20, 30, land)
    f = ground.Filled(tmp_path / "cache", ground.EPSG, sea=_Sea(), at=str(tmp_path), names={"20_30": "a"})
    at = west + 1250.0
    f.load_corridor(np.array([[at - 50.0, north - 600.0], [at + 50.0, north - 600.0]]), 700.0)
    x = at + np.array([-60.0, -10.0, 0.0, 10.0, 60.0, 300.0, 600.0])
    got = f.sample(x, np.full(len(x), north - 600.0))
    assert np.isfinite(got).all()
    assert got[0] == pytest.approx(1.0, abs=0.01) and got[4] == pytest.approx(1.4, abs=0.01)
    assert 1.0 <= got[1] < got[2] < got[3] <= 1.4 and got[2] == pytest.approx(1.2, abs=0.03)
    assert got[5] == pytest.approx(1.4, abs=0.01)  # 180 m from the nearest bank
    assert got[6] == pytest.approx(-0.4)  # further than REACH_M


def test_the_list_of_sheets_is_kept_and_an_old_one_does_where_there_s_no_answer(tmp_path, monkeypatch):
    west, north = ground.WEST + 26 * 5000, ground.NORTH - 41 * 6250
    ring = [[west, north], [west + 5000, north], [west + 5000, north - 6250], [west, north - 6250], [west, north]]
    listed = {"features": [{"properties": {"kaartbladNr": "M_51BZ2"}, "geometry": {"coordinates": [ring]}}]}
    asked = []

    def get(url, **how):
        asked.append(url)
        if len(asked) > 1:
            raise OSError("no answer")
        return types.SimpleNamespace(raise_for_status=lambda: None, json=lambda: listed)

    monkeypatch.setattr(ground.patience, "get", get)
    monkeypatch.setattr(ground.patience, "ask", lambda url, call, read: read(call(10)))
    assert ground.sheets(tmp_path) == {"26_41": "M_51BZ2"} == ground.sheets(tmp_path) and len(asked) == 1
    path = tmp_path / "ahn" / "sheets.json"
    os.utime(path, (0, 0))
    assert ground.sheets(tmp_path) == {"26_41": "M_51BZ2"} and len(asked) == 2
    path.write_text(json.dumps(None))
    with pytest.raises(OSError):
        ground.sheets(tmp_path / "elsewhere")


def test_it_is_credited():
    assert ground.SURVEY.licence == "CC0 1.0" and "Rijkswaterstaat" in ground.SURVEY.holder
