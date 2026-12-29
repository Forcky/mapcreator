"""The world's 30 m heights (`providers.copernicus.glo30`), from degree squares on the disk."""

import numpy as np
import pytest
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin

from mapcreator.providers.copernicus import glo30

EPSG = 25830
TO_WORK = Transformer.from_crs(7844, EPSG, always_xy=True)


def squares(tmp_path, **heights):
    """Squares of 100 by 100 cells, named by their south-west corner (`W002_53`), each of one height."""
    for name, z in heights.items():
        lon, lat = (-1 if name[0] == "W" else 1) * int(name[1:4]), int(name[5:])
        with rasterio.open(tmp_path / f"{glo30.square_name(lon, lat)}.tif", "w", driver="GTiff", width=100, height=100, count=1,
                           dtype="float32", crs="EPSG:4326", transform=from_origin(lon, lat + 1, 0.01, 0.01)) as ds:
            ds.write(np.full((100, 100), z, np.float32), 1)
    return glo30.Glo30(tmp_path / "cache", EPSG, url=str(tmp_path / "{name}.tif"))


def test_a_square_is_named_by_its_south_west_corner():
    assert glo30.square_name(-2, 53) == "Copernicus_DSM_COG_10_N53_00_W002_00_DEM"
    assert glo30.square_name(147, -43) == "Copernicus_DSM_COG_10_S43_00_E147_00_DEM"


def test_heights_run_across_two_squares_and_the_sea_is_nought(tmp_path):
    dem = squares(tmp_path, W002_53=100.0, W001_53=140.0)
    line = np.column_stack(TO_WORK.transform([-1.5, -0.5], [53.5, 53.5]))
    assert dem.load_corridor(line, 100.0) > 0
    x, y = TO_WORK.transform(np.array([-1.5, -1.0001, -0.9999, -0.5]), np.full(4, 53.5))
    assert dem.sample(x, y).tolist() == [100.0, 100.0, 140.0, 140.0]  # to the squares' very edge
    coast = np.column_stack(TO_WORK.transform([-1.5, -1.5], [53.1, 52.9]))  # no square south of 53: the sea
    dem.load_corridor(coast, 100.0)
    x, y = TO_WORK.transform(np.array([-1.5, -1.5, 3.5]), np.array([53.05, 52.95, 53.5]))
    got = dem.sample(x, y)
    assert got[:2].tolist() == [100.0, 0.0] and np.isnan(got[2])


def test_a_server_that_fails_is_not_the_sea(tmp_path, monkeypatch):
    def fails(*a, **kw):
        raise rasterio.errors.RasterioIOError("HTTP response code: 503")

    monkeypatch.setattr(glo30, "BlockRaster", fails)
    dem = glo30.Glo30(tmp_path, EPSG)
    with pytest.raises(rasterio.errors.RasterioIOError):
        dem.load_corridor(np.column_stack(TO_WORK.transform([-1.5, -1.4], [53.5, 53.5])), 100.0)


def test_its_licence_asks_for_its_own_words():
    assert "© DLR e.V." in glo30.ATTRIBUTION.holder and "do not incur any liability" in glo30.ATTRIBUTION.note
