"""The tile cache must sample exactly like reading the whole raster, across tile edges."""

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString

from mapcreator.providers.raster import BlockRaster
from mapcreator.providers.tas_list.dem import BLOCK, TasDem

X0, Y0, RES = 500000.0, 5300000.0, 2.0


@pytest.fixture()
def plane_dem(tmp_path):
    """A 1300 x 1100 px plane z = 0.01 x' + 0.02 y' + 5, with a nodata hole."""
    h, w = 1100, 1300
    cols, rows = np.meshgrid(np.arange(w), np.arange(h))
    x = X0 + (cols + 0.5) * RES
    y = Y0 - (rows + 0.5) * RES
    z = (0.01 * (x - X0) + 0.02 * (Y0 - y) + 5).astype(np.float32)
    z[50:60, 50:60] = -9999
    path = tmp_path / "dem.tif"
    with rasterio.open(path, "w", driver="GTiff", width=w, height=h, count=1, dtype="float32", crs="EPSG:28355",
                       transform=from_origin(X0, Y0, RES, RES), nodata=-9999, tiled=True, blockxsize=512,
                       blockysize=512) as ds:
        ds.write(z, 1)
    return path


def test_sampling_matches_the_plane_across_tile_edges(plane_dem, tmp_path):
    dem = TasDem(str(plane_dem), tmp_path / "cache", workers=2)
    # A line crossing the tile boundary at column 512 and row 512.
    line = np.array([[X0 + 900, Y0 - 900], [X0 + 1200, Y0 - 1200]])
    dem.load_corridor(line, 50)
    xs = np.linspace(X0 + 900, X0 + 1200, 301)
    ys = np.linspace(Y0 - 900, Y0 - 1200, 301)
    expected = 0.01 * (xs - X0) + 0.02 * (Y0 - ys) + 5
    assert dem.sample(xs, ys) == pytest.approx(expected, abs=1e-4)
    assert BLOCK * RES < 1200  # the test really crosses a boundary


def test_only_tiles_near_the_corridor_are_loaded_and_cached(plane_dem, tmp_path):
    dem = TasDem(str(plane_dem), tmp_path / "cache", workers=2)
    dem.load_corridor(np.array([[X0 + 100, Y0 - 100], [X0 + 200, Y0 - 120]]), 20)
    assert set(dem.blocks) == {(0, 0)}
    assert len(list(dem.cache.glob("*.npy"))) == 1
    # Outside loaded tiles is NaN, not a silent zero.
    assert np.isnan(dem.sample([X0 + 2400], [Y0 - 2000]))[0]


def test_a_file_s_own_smaller_copy_samples_like_the_file(plane_dem, tmp_path):
    from rasterio.enums import Resampling

    with rasterio.open(plane_dem, "r+") as ds:
        ds.build_overviews([2, 4], Resampling.average)
    line = np.array([[X0 + 900, Y0 - 900], [X0 + 1200, Y0 - 1200]])
    whole, small = (BlockRaster(str(plane_dem), tmp_path / "cache", overview=k) for k in (0, 4))
    for dem in (whole, small):
        dem.load_corridor(line, 50)
    assert small.res_x == 4 * whole.res_x and small.cache != whole.cache  # neither takes the other's kept tiles
    assert small.sample(*line.T) == pytest.approx(whole.sample(*line.T), abs=0.01)


def test_nodata_reads_as_nan(plane_dem, tmp_path):
    dem = TasDem(str(plane_dem), tmp_path / "cache", workers=1)
    dem.load_corridor(LineString([(X0, Y0 - 1), (X0 + 300, Y0 - 1)]).coords, 200)
    assert np.isnan(dem.sample([X0 + 110], [Y0 - 110]))[0]


def test_a_peak_that_is_not_ground_is_taken_off_where_it_is_named(tmp_path):
    from mapcreator.providers.tas_list.dem import NOT_GROUND

    e, n, r = NOT_GROUND[0]
    x0, y0 = round(e) - 400.0, round(n) + 400.0
    cols, rows = np.meshgrid(np.arange(400), np.arange(400))
    x, y = x0 + (cols + 0.5) * RES, y0 - (rows + 0.5) * RES
    ground = 21 + 0.03 * (y - n) - 0.02 * (x - e)

    def cone(cx, cy):
        return np.maximum(0.0, 20 * (1 - np.hypot(x - cx, y - cy) / 12))

    # The named peak, and one just like it 200 m away, which may be rock.
    path = tmp_path / "hobart.tif"
    with rasterio.open(path, "w", driver="GTiff", width=400, height=400, count=1, dtype="float32", crs="EPSG:28355",
                       transform=from_origin(x0, y0, RES, RES), nodata=-9999) as ds:
        ds.write((ground + cone(e, n) + cone(e + 200, n)).astype(np.float32), 1)
    dem = TasDem(str(path), tmp_path / "cache", workers=1)
    dem.load_corridor(np.array([[e - 300, n], [e + 300, n]]), 200)
    at = np.linspace(-r - 10, r + 10, 101)
    across = dem.sample(e + at, np.full(101, n))
    assert across == pytest.approx(21 - 0.02 * at, abs=0.05)
    assert float(dem.sample(e, n)) == pytest.approx(21, abs=0.05)
    assert dem.sample([e + 200], [n])[0] > 30
    # Never raised.
    assert (dem.sample(e + at, np.full(101, n)) <= BlockRaster.sample(dem, e + at, np.full(101, n)) + 1e-9).all()
