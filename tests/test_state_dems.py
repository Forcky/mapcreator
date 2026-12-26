"""State elevation sources: Victoria's tiles, the ArcGIS exportImage fetcher, NSW's sheets and their dated credit, extents."""

import io
import os
import time
import zipfile
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
import rasterio
from pyproj import CRS, Transformer
from rasterio.transform import from_origin

from mapcreator.providers import arcgis, tiled
from mapcreator.providers.nsw import dem_5m
from mapcreator.providers.nsw.dem_5m import NswDem5m
from mapcreator.providers.nsw.dem_5m_sheets import sheets
from mapcreator.providers.vic import dem_10m

TILE = Path(__file__).parent / "data" / "vicmap_10m_z15_20112_29614.lerc"


def test_a_real_vicmap_tile_decodes_to_256_square_heights():
    a = dem_10m.decode(TILE.read_bytes())
    assert a.shape == (256, 256) and a.dtype == np.float32
    assert np.isfinite(a).all() and 350 < float(a.min()) < float(a.max()) < 600  # the Dandenong Ranges


def test_the_tiled_grid_asks_for_the_right_web_mercator_tile(monkeypatch):
    urls = []

    def fake_get(url, **kw):
        urls.append(url)
        return httpx.Response(200, content=TILE.read_bytes(), request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", fake_get)
    i, j = 29614 - 2 ** 14, 2 ** 14 - 20112 - 1
    t = dem_10m.TILE_M
    dem_10m.tile_fetch((i * t, j * t, (i + 1) * t, (j + 1) * t), 256)
    assert urls[0].endswith("/tile/15/20112/29614")


def test_vicmap_tiles_with_no_data_read_as_nan(monkeypatch):
    monkeypatch.setattr(httpx, "get", lambda url, **kw: httpx.Response(404, request=httpx.Request("GET", url)))
    assert np.isnan(dem_10m.tile_fetch((0, 0, dem_10m.TILE_M, dem_10m.TILE_M), 256)).all()


def geotiff(values: np.ndarray) -> bytes:
    buf = io.BytesIO()
    with rasterio.MemoryFile() as mem:
        with mem.open(driver="GTiff", width=values.shape[1], height=values.shape[0], count=1, dtype="float32",
                      crs="EPSG:4283", transform=from_origin(150.0, -33.0, 0.001, 0.001)) as ds:
            ds.write(values.astype("float32"), 1)
        buf.write(mem.read())
    return buf.getvalue()


def test_export_image_reads_heights_and_turns_no_data_into_nan(monkeypatch):
    values = np.full((4, 4), 123.5)
    values[0, 0] = arcgis.NO_DATA
    seen = {}

    def fake_get(url, params=None, **kw):
        seen.update(params)
        return httpx.Response(200, content=geotiff(values), request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", fake_get)
    a = arcgis.export_image_fetcher("https://example.org/ImageServer", 4283,
                                    mosaic_rule={"where": "res_value<=1"})((150.0, -33.004, 150.004, -33.0), 4)
    assert np.isnan(a[0, 0]) and (a[np.isfinite(a)] == 123.5).all()
    assert seen["pixelType"] == "F32" and seen["imageSR"] == "4283" and '"res_value<=1"' in seen["mosaicRule"]


def test_export_image_refuses_an_error_dressed_as_a_tiff(monkeypatch):
    # A request the server can't serve comes back HTTP 200, image/tiff, with a short JSON error as the body.
    body = b'{"error":{"code":500,"message":"Error exporting image"}}'
    monkeypatch.setattr(httpx, "get", lambda url, **kw: httpx.Response(
        200, content=body, headers={"content-type": "image/tiff"}, request=httpx.Request("GET", url)))
    with pytest.raises(RuntimeError, match="not a GeoTIFF"):
        arcgis.export_image_fetcher("https://example.org/ImageServer", 4283)((0, 0, 1, 1), 4)


def nsw_sheet(path: Path, name: str, lon: float, lat: float, height=lambda e, n: 500 + (e - 745000) / 100):
    """A zip as Spatial Services packs a sheet, 1.5 km square in MGA zone 55, centred on a place."""
    x, y = Transformer.from_crs(4283, 28355, always_xy=True).transform(lon, lat)
    west, south, size = round(x) - 750, round(y) - 750, 300
    e = west + (np.arange(size) + 0.5) * 5
    n = south + (size - np.arange(size) - 0.5) * 5
    rows = height(*np.meshgrid(e, n))
    head = f"ncols {size}\nnrows {size}\nxllcorner {west}\nyllcorner {south}\ncellsize 5\nnodata_value -9999\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{name}.asc", head + "\n".join(" ".join(f"{v:.3f}" for v in r) for r in rows))
        z.writestr(f"{name}.prj", CRS.from_epsg(28355).to_wkt("WKT1_ESRI"))


def near_bathurst(lon=149.55, lat=-33.45):
    x, y = Transformer.from_crs(4283, 28355, always_xy=True).transform(lon, lat)
    return np.column_stack([np.linspace(x - 100, x + 100, 50), np.full(50, y)])


def test_an_nsw_sheet_is_fetched_once_and_read_in_place(tmp_path):
    asked = []

    def get(url, path):
        asked.append(url)
        nsw_sheet(path, path.stem, 149.55, -33.45)

    xy = near_bathurst()
    dem = NswDem5m(tmp_path, 28355, get=get)
    dem.load_corridor(xy, 50)
    assert asked == ["https://portal.spatial.nsw.gov.au/download/dem/55/Bathurst-DEM-AHD_55_5m.zip"]
    assert dem.sample(xy[:, 0], xy[:, 1]) == pytest.approx(500 + (xy[:, 0] - 745000) / 100, abs=0.02)
    assert np.isnan(dem.sample(xy[0, 0] - 1000, xy[0, 1]))  # past the grid's end is no data, not -9999

    again = NswDem5m(tmp_path, 28355, get=get)
    again.load_corridor(xy + [300.0, 0.0], 50)
    assert len(asked) == 1


def test_nsw_is_credited_with_the_date_its_sheet_was_extracted(tmp_path):
    archive = tmp_path / "nsw_dem_5m_sheets" / "sheets" / "Bathurst-DEM-AHD_55_5m.zip"
    nsw_sheet(archive, archive.stem, 149.55, -33.45)
    then = datetime(2026, 3, 4, 12).timestamp()
    os.utime(archive, (then, then))
    for _ in range(2):  # cut from the sheet, then from the cached tiles
        dem = NswDem5m(tmp_path, 28355, get=lambda *a: pytest.fail("the sheet is already here"))
        dem.load_corridor(near_bathurst(), 50)
        assert dem.attribution.holder.endswith("data extracted 2026-03-04")
        assert "CC BY 3.0 AU" in dem.attribution.line()


def test_a_damaged_nsw_sheet_is_asked_for_again(tmp_path, monkeypatch):
    monkeypatch.setattr(tiled, "RETRY_WAIT_S", 0.0)
    asked = []

    def get(url, path):
        asked.append(url)
        if len(asked) == 1:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"not a zip")
        else:
            nsw_sheet(path, path.stem, 149.55, -33.45)

    dem = NswDem5m(tmp_path, 28355, get=get)
    dem.load_corridor(near_bathurst(), 10)
    assert len(asked) == 2 and np.isfinite(dem.sample(*near_bathurst().T)).all()


def test_a_download_cut_short_leaves_nothing_behind(tmp_path, monkeypatch):
    class Cut(httpx.Response):
        def iter_bytes(self, n=None):
            yield b"half"

    @contextmanager
    def stream(method, url, **kw):
        yield Cut(200, headers={"content-length": "8"}, request=httpx.Request(method, url))

    monkeypatch.setattr(httpx, "stream", stream)
    with pytest.raises(RuntimeError, match="stopped at 4 bytes"):
        dem_5m.download("https://example.org/a.zip", tmp_path / "a.zip")
    assert not list(tmp_path.iterdir())


def kept_sheets(folder: Path, hours_ago: dict[str, float]) -> None:
    folder.mkdir(parents=True)
    for name, hours in hours_ago.items():
        used = time.time() - hours * 3600
        for suffix, when in ((".zip", used - 1e6), (".tif", used)):  # fetched long before it was last used
            (folder / (name + suffix)).write_bytes(bytes(100))
            os.utime(folder / (name + suffix), (when, when))


@pytest.fixture
def disk(monkeypatch):
    """A small disk: sheets of 200 bytes, three kept at most, and 1,000 to stay free."""
    free = {"bytes": 10_000}
    monkeypatch.setattr(dem_5m, "SHEET_ROOM", 200)
    monkeypatch.setattr(dem_5m, "MOST_KEPT", 600)
    monkeypatch.setattr(dem_5m, "LEAVE_FREE", 1_000)
    monkeypatch.setattr(dem_5m.shutil, "disk_usage", lambda path: SimpleNamespace(free=free["bytes"]))
    return free


def test_the_nsw_sheets_used_longest_ago_make_room_for_the_next(tmp_path, disk):
    kept_sheets(tmp_path / "s", {"a": 9, "b": 30, "c": 20})
    dem_5m.make_room(tmp_path / "s")
    assert sorted(f.name for f in (tmp_path / "s").iterdir()) == ["a.tif", "a.zip", "c.tif", "c.zip"]


def test_an_nsw_sheet_in_use_is_kept_even_over_the_limit(tmp_path, disk):
    kept_sheets(tmp_path / "s", {"a": 0.1, "b": 0.2, "c": 0.3, "d": 0.4})
    dem_5m.make_room(tmp_path / "s")
    assert len(list((tmp_path / "s").iterdir())) == 8


def test_no_nsw_sheet_is_fetched_when_the_disk_is_nearly_full(tmp_path, disk, monkeypatch):
    monkeypatch.setattr(tiled, "RETRY_WAIT_S", 0.0)
    disk["bytes"] = 1_100
    folder = tmp_path / "nsw_dem_5m_sheets" / "sheets"
    kept_sheets(folder, {"old": 9})
    dem = NswDem5m(tmp_path, 28355, get=lambda *a: pytest.fail("there's no room for it"))
    with pytest.raises(RuntimeError, match="no room"):
        dem.load_corridor(near_bathurst(), 10)
    assert not list(folder.iterdir())  # what could be removed was


def test_a_road_built_again_needs_no_nsw_sheet(tmp_path):
    dem = NswDem5m(tmp_path, 28355, get=lambda url, path: nsw_sheet(path, path.stem, 149.55, -33.45))
    dem.load_corridor(near_bathurst(), 10)
    for f in dem.sheet_dir.iterdir():
        f.unlink()
    again = NswDem5m(tmp_path, 28355, get=lambda *a: pytest.fail("its tiles are kept"))
    again.load_corridor(near_bathurst(), 10)
    assert np.isfinite(again.sample(*near_bathurst().T)).all()


def test_the_gap_at_an_nsw_sheets_edge_is_closed_and_no_other():
    a = np.full((8, 8), 7.0, dtype=np.float32)
    a[:, -2:] = a[0] = np.nan
    a[4, 3] = np.nan
    b = dem_5m.close_seam(a.copy(), west=False, east=True, south=False, north=False)
    assert np.isfinite(b[1:4]).all() and np.isnan(b[0]).all() and np.isnan(b[4, 3])


def test_the_nsw_sheets_cover_the_act_and_lord_howe_is_not_one():
    index = sheets()
    assert len(index) == 343
    assert index[298, -71] == (55, "Canberra-DEM-AHD_55_5m") and index[300, -68] == (56, "Katoomba-DEM-AHD_56_5m")
    assert (318, -64) not in index


def test_nsw_is_asked_after_ga_and_only_near_nsw(tmp_path):
    from mapcreator.providers.ga.dem_5m import fine_sources

    assert [f.name for f in fine_sources(tmp_path, 28355)][:2] == ["ga_dem_5m", "nsw_dem_5m_sheets"]
    dem = NswDem5m(tmp_path, 28355)
    assert dem.covers(149.54, -33.46, 149.57, -33.43)  # Mount Panorama
    assert dem.covers(149.1, -35.3, 149.2, -35.2)  # Canberra
    assert not dem.covers(144.2, -36.8, 144.3, -36.7)  # Bendigo
    assert not dem.covers(152.0, -28.3, 152.1, -28.2)  # Warwick, Queensland


def test_a_source_is_only_asked_about_roads_inside_its_extent(tmp_path):
    from mapcreator.providers.vic.dem_10m import VicDem10m

    vic = VicDem10m(tmp_path, 28355, fetch=lambda *a: pytest.fail("asked about a road outside Victoria"))
    assert vic.covers(144.9, -37.9, 145.0, -37.8)  # Melbourne
    assert not vic.covers(151.1, -33.9, 151.2, -33.8)  # Sydney
