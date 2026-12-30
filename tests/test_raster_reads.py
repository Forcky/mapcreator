"""Rasters read from a web server that's slow, or fails (`providers.raster.reading`)."""

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from mapcreator.providers import raster
from mapcreator.providers.copernicus.glo30 import Glo30


class Server:
    """A file on this machine: each of the first `stalls` answers stops halfway for longer than the first try may take. With
    `code`, that's the answer to all."""

    def __init__(self, data: bytes, stalls: int = 0, code: int = 0):
        self.asked = 0
        outer = self
        left = [stalls]

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def _head(self, a: int, b: int) -> bool:
                self.send_response(code or (206 if "Range" in self.headers else 200))
                self.send_header("Content-Length", "0" if code else str(b - a))
                if not code:
                    self.send_header("Content-Range", f"bytes {a}-{b - 1}/{len(data)}")
                self.end_headers()
                return not code

            def do_HEAD(self):
                self._head(0, len(data))

            def do_GET(self):
                outer.asked += 1
                a, b = self.headers.get("Range", f"bytes=0-{len(data) - 1}").removeprefix("bytes=").split("-")
                a, b = int(a), min(int(b) + 1, len(data))
                if not self._head(a, b):
                    return
                try:
                    if left[0] > 0:
                        left[0] -= 1
                        self.wfile.write(data[a:(a + b) // 2])
                        self.wfile.flush()
                        time.sleep(1.5)
                        a = (a + b) // 2
                    self.wfile.write(data[a:b])
                except OSError:
                    pass  # it had stopped waiting

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http.daemon_threads = True
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        self.url = f"/vsicurl/http://127.0.0.1:{self.http.server_port}"


@pytest.fixture
def serve(tmp_path, monkeypatch):
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.setenv(name, "127.0.0.1")
    monkeypatch.setattr(raster, "LIMITS_S", (1.0, 20.0, 20.0))
    monkeypatch.setattr(raster, "WAIT_S", 0.0)
    monkeypatch.setattr(raster, "_failing", {})
    path = tmp_path / "heights.tif"
    heights = np.arange(256 * 256, dtype=np.float32).reshape(256, 256)
    with rasterio.open(path, "w", driver="GTiff", width=256, height=256, count=1, dtype="float32", crs="EPSG:28355",
                       transform=from_origin(500_000, 5_300_000, 10, 10), tiled=True, blockxsize=128, blockysize=128) as f:
        f.write(heights, 1)
    servers = []

    def start(**how) -> Server:
        servers.append(Server(path.read_bytes(), **how))
        return servers[-1]

    yield start
    for s in servers:
        s.http.shutdown()


def test_a_read_that_takes_too_long_is_made_again_with_more_time(serve, tmp_path, caplog):
    server = serve(stalls=2)  # GDAL alone would remember the first and never ask again
    found = raster.BlockRaster(f"{server.url}/heights.tif", tmp_path / "cache")
    assert found._read_block((1, 0))[0, :3].tolist() == [128.0, 129.0, 130.0]
    assert "trying again" in caplog.text


@pytest.mark.parametrize("code", [403, 404])
def test_a_file_the_server_hasn_t_got_is_asked_for_once(serve, tmp_path, caplog, code):
    server = serve(code=code)
    with pytest.raises(rasterio.errors.RasterioIOError, match=str(code)):
        raster.reading(f"{server.url}/heights.tif", lambda ds: ds.width)
    assert "trying again" not in caplog.text
    if code == 404:  # a square of the sea
        assert Glo30(tmp_path / "cache", 28355, url=server.url + "/{name}.tif")._square(147, -43) is None


def test_a_site_that_failed_at_every_try_is_asked_once_a_read_for_a_while(serve, caplog, monkeypatch):
    server = serve(code=503)
    for name, more in (("a", 2), ("b", 0)):
        with pytest.raises(rasterio.errors.RasterioIOError, match="503"):
            raster.reading(f"{server.url}/{name}.tif", lambda ds: ds.width)
        assert caplog.text.count("trying again") == more
        caplog.clear()
    monkeypatch.setattr(raster, "ASK_AGAIN_S", 0.0)
    with pytest.raises(rasterio.errors.RasterioIOError):
        raster.reading(f"{server.url}/c.tif", lambda ds: ds.width)
    assert caplog.text.count("trying again") == 2


def test_a_file_on_disk_is_read_once(tmp_path, monkeypatch):
    monkeypatch.setattr(raster.time, "sleep", lambda s: pytest.fail("it waited"))
    with pytest.raises(rasterio.errors.RasterioIOError):
        raster.reading(str(tmp_path / "none.tif"), lambda ds: ds.width)


def test_many_points_are_looked_up_a_lot_at_a_time(tmp_path, monkeypatch):
    path = tmp_path / "hill.tif"
    values = np.random.default_rng(3).uniform(0, 50, (90, 90)).astype(np.float32)
    with rasterio.open(path, "w", driver="GTiff", width=90, height=90, count=1, dtype="float32", crs="EPSG:28355",
                       transform=from_origin(1000, 2090, 1, 1)) as ds:
        ds.write(values, 1)
    dem = raster.BlockRaster(str(path), tmp_path / "cache", region_epsg=28355, block=32)
    dem.load_corridor([(1010, 2010), (1080, 2080)], 200)
    x, y = np.random.default_rng(4).uniform([[990], [1990]], [[1100], [2100]], (2, 1200)).reshape(2, 40, 30)  # some off it
    sizes, cells = [], raster.BlockRaster._cells
    monkeypatch.setattr(raster.BlockRaster, "_cells", lambda self, r, c, fill: sizes.append(r.size) or cells(self, r, c, fill))
    whole, nearest = dem.sample(x, y), dem.sample_nearest(x, y, fill=-1)
    assert whole.shape == x.shape and np.isnan(whole).any() and np.isfinite(whole).any() and max(sizes) == 1200
    sizes.clear()
    monkeypatch.setattr(raster, "LOT_POINTS", 100)
    np.testing.assert_array_equal(dem.sample(x, y), whole)
    np.testing.assert_array_equal(dem.sample_nearest(x, y, fill=-1), nearest)
    assert max(sizes) == 100
    assert dem.sample(1040.0, 2040.0).shape == () and dem.sample(np.zeros(0), np.zeros(0)).shape == (0,)
