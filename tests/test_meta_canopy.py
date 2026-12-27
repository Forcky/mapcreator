"""Meta/WRI canopy mask (providers/meta/canopy.py): tile names, the "canopy near" answer, caching and failures."""

import numpy as np
import pytest
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin

from mapcreator.providers.meta import canopy as mc

MGA55 = 28355
POINT = (530925.0, 5263889.0)  # on Grasstree Hill Road, Tasmania
RES = 1.1943285669558747  # the dataset's pixel size, Web Mercator metres


@pytest.mark.parametrize("lon, lat, qk", [
    (147.37176, -42.78214, "313010023"),  # Grasstree Hill: the tile the M3 comparison read
    (147.03, -43.26, "313010201"),  # Esperance coast road
    (145.9, -42.15, "313001131"),  # Lyell Highway, Mt Arrowsmith
])
def test_quadkeys_name_the_datasets_tiles(lon, lat, qk):
    assert mc.quadkey(*mc.tile_xy(lon, lat)) == qk


def test_many_points_tiles_are_named_as_one_s_is():
    lon, lat = np.random.default_rng(2).uniform([112, -44], [155, -10], (500, 2)).T
    many = mc.MetaCanopy("unused", MGA55)._quadkeys(lon, lat)
    assert many.tolist() == [mc.quadkey(*mc.tile_xy(a, b)) for a, b in zip(lon, lat)]


def _tile(folder, value_at_point=12, size=600, corrupt=False):
    """A small stand-in for the dataset's GeoTIFF, named by the point's quadkey, with a 4 x 4 px crown on the point."""
    lon, lat = Transformer.from_crs(MGA55, 4326, always_xy=True).transform(*POINT)
    qk = mc.quadkey(*mc.tile_xy(lon, lat))
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{qk}.tif"
    if corrupt:
        path.write_bytes(b"not a tiff")
        return path
    mx, my = Transformer.from_crs(MGA55, 3857, always_xy=True).transform(*POINT)
    half = size // 2
    data = np.zeros((size, size), np.uint8)
    data[half - 2:half + 2, half - 2:half + 2] = value_at_point
    with rasterio.open(path, "w", driver="GTiff", width=size, height=size, count=1, dtype="uint8", crs="EPSG:3857",
                       transform=from_origin(mx - half * RES, my + half * RES, RES, RES)) as d:
        d.write(data, 1)
    return path


def _line():
    return np.array([[POINT[0] - 50, POINT[1]], [POINT[0] + 50, POINT[1]]])


def test_canopy_counts_within_reach_and_is_cached(tmp_path):
    path = _tile(tmp_path / "tiles")
    url = str(tmp_path / "tiles" / "{quadkey}.tif")
    x = np.array([POINT[0], POINT[0] + 3.0, POINT[0] + 20.0])
    y = np.full(3, POINT[1])

    meta = mc.MetaCanopy(tmp_path / "cache", MGA55, url_template=url)
    meta.load_corridor(_line(), 30)
    assert meta.canopy_near(x, y).tolist() == [True, True, False]  # on the crown, 3 m off, 20 m off

    path.unlink()  # a rebuild reads only the cache
    again = mc.MetaCanopy(tmp_path / "cache", MGA55, url_template=url)
    again.load_corridor(_line(), 30)
    assert again.canopy_near(x, y).tolist() == [True, True, False]


def test_a_corridor_over_many_chunks_reads_as_the_whole_file_does(tmp_path, monkeypatch):
    from scipy.ndimage import maximum_filter
    monkeypatch.setattr(mc, "CHUNK", 64)
    monkeypatch.setattr(mc, "READ_ROWS", 25)
    path = _tile(tmp_path / "tiles", size=300)
    data = (np.random.default_rng(3).random((300, 300)) > 0.995).astype(np.uint8) * 9
    with rasterio.open(path, "r+") as d:
        d.write(data, 1)
    meta = mc.MetaCanopy(tmp_path / "cache", MGA55, url_template=str(tmp_path / "tiles" / "{quadkey}.tif"))
    # Down past the file's edge, with one chunk already read: it isn't read again.
    line = np.array([[POINT[0] - 20, POINT[1] + 400], [POINT[0] + 60, POINT[1] - 100]])
    meta.load_corridor(np.array([[POINT[0], POINT[1] + 60], [POINT[0] + 5, POINT[1] + 60]]), 5)
    before = dict(meta.chunks)
    meta.load_corridor(line, 20)
    assert 0 < len(before) < len(meta.chunks) < 25 and all(meta.chunks[k] is v for k, v in before.items())
    reach = 6  # pixels: 5 m at this latitude
    near = maximum_filter(np.pad(data > mc.CANOPY_M, reach), size=2 * reach + 1)[reach:-reach, reach:-reach]
    for (_, cx, cy), chunk in meta.chunks.items():
        assert np.array_equal(chunk, near[cy * 64:(cy + 1) * 64, cx * 64:(cx + 1) * 64])
    again = mc.MetaCanopy(tmp_path / "cache", MGA55, url_template="nowhere/{quadkey}")
    again.load_corridor(line, 20)  # from the cache
    assert again.chunks and all(np.array_equal(v, meta.chunks[k]) for k, v in again.chunks.items())


def test_low_vegetation_is_not_canopy(tmp_path):
    _tile(tmp_path / "tiles", value_at_point=2)  # 2 m: not above CANOPY_M
    meta = mc.MetaCanopy(tmp_path / "cache", MGA55, url_template=str(tmp_path / "tiles" / "{quadkey}.tif"))
    meta.load_corridor(_line(), 30)
    assert not meta.canopy_near([POINT[0]], [POINT[1]])[0]


def test_no_file_for_the_quadkey_means_no_opinion(tmp_path):
    (tmp_path / "tiles").mkdir()
    meta = mc.MetaCanopy(tmp_path / "cache", MGA55, url_template=str(tmp_path / "tiles" / "{quadkey}.tif"))
    meta.load_corridor(_line(), 30)  # the dataset has no tile here (open sea, say): not an error
    assert meta.canopy_near([POINT[0], POINT[0] + 20], [POINT[1], POINT[1]]).all()  # WorldCover's answer stands
    assert meta.missing


def test_a_failed_read_is_an_error_not_an_empty_forest(tmp_path):
    _tile(tmp_path / "tiles", corrupt=True)
    meta = mc.MetaCanopy(tmp_path / "cache", MGA55, url_template=str(tmp_path / "tiles" / "{quadkey}.tif"))
    with pytest.raises(rasterio.errors.RasterioIOError):
        meta.load_corridor(_line(), 30)  # the scenery stage catches this and keeps WorldCover alone


@pytest.mark.parametrize("message, missing", [
    ("HTTP response code: 404", True),
    ("/tmp/tiles/31.tif: No such file or directory", True),
    ("HTTP response code: 503", False),
    ("'/tmp/run-404/31.tif' not recognized as being in a supported file format.", False),
    ("Read failed: got 404 bytes, wanted 65536", False),
])
def test_only_an_answer_that_there_is_no_file_counts_as_none(message, missing):
    assert mc._missing(rasterio.errors.RasterioIOError(message)) is missing


def test_the_mask_can_be_switched_off(monkeypatch):
    from mapcreator import config
    monkeypatch.setenv("MAPCREATOR_META_CANOPY", "0")
    assert config.load().meta_canopy is False
    monkeypatch.setenv("MAPCREATOR_META_CANOPY", "1")
    assert config.load().meta_canopy is True
