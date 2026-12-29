"""Tiles out of one PMTiles file (`providers.pmtiles`), and heights out of the tiles (`providers.mapterhorn`)."""

import gzip
import io
import os

import httpx
import numpy as np
import pytest
import shapely
from PIL import Image

from mapcreator.providers import mapterhorn, pmtiles
from mapcreator.providers.base import Attribution

CREDIT = Attribution(dataset="A survey", holder="Its owner", licence="CC BY 4.0", licence_url="https://example.org")


def varint(n):
    out = bytearray()
    while True:
        out.append(n & 0x7F | (0x80 if n > 0x7F else 0))
        n >>= 7
        if not n:
            return bytes(out)


def listed(rows):
    """A part of the list, packed: rows of first tile, run, length, offset."""
    first = [r[0] for r in rows]
    values = [len(rows), *np.diff([0, *first]).tolist(), *(r[1] for r in rows), *(r[2] for r in rows)]
    follows = None
    for _, _, length, offset in rows:
        values.append(0 if offset == follows else offset + 1)
        follows = offset + length
    return gzip.compress(b"".join(varint(int(v)) for v in values))


def file(tiles, zooms=(0, 16), leaves=False):
    """A PMTiles file of `tiles`, {(z, x, y): bytes}; with `leaves`, its root names one more list."""
    order = sorted(tiles, key=lambda k: pmtiles.tile_id(*k))
    body, rows = b"", []
    for k in order:
        rows.append((pmtiles.tile_id(*k), 1, len(tiles[k]), len(body)))
        body += tiles[k]
    inner = listed(rows)
    root = listed([(rows[0][0], 0, len(inner), 0)]) if leaves else inner
    at = pmtiles.HEADER.size
    leaf = inner if leaves else b""
    head = pmtiles.HEADER.pack(b"PMTiles", 3, at, len(root), 0, 0, at + len(root), len(leaf), at + len(root) + len(leaf),
                               len(body), len(rows), len(rows), len(rows), 1, pmtiles.GZIP, 1, 4, *zooms)
    return head + root + leaf + body


class Server:
    def __init__(self, files):
        self.files, self.asked = files, []

    def __call__(self, request):
        name = request.url.path.lstrip("/")
        self.asked.append((name, request.headers["range"]))
        if name not in self.files:
            return httpx.Response(404)
        a, b = (int(v) for v in request.headers["range"].removeprefix("bytes=").split("-"))
        data = self.files[name]
        etag = f'"{len(data)}"'
        if request.headers.get("if-match", etag) != etag:
            return httpx.Response(412)
        return httpx.Response(206, content=data[a:b + 1], headers={"etag": etag})

    def client(self):
        return httpx.Client(transport=httpx.MockTransport(self))


def opened(tmp_path, server, name="a.pmtiles"):
    return pmtiles.PmTiles(f"https://tiles.test/{name}", tmp_path, client=server.client())


def test_a_tiles_number_runs_along_a_hilbert_curve():
    # The four examples of the format's own description, and that every tile of a zoom has a number of its own.
    assert [pmtiles.tile_id(*k) for k in ((0, 0, 0), (1, 0, 0), (1, 0, 1), (1, 1, 1), (1, 1, 0), (2, 0, 0))] == [
        0, 1, 2, 3, 4, 5]
    assert pmtiles.tile_id(12, 3423, 1763) == 19078479
    assert {pmtiles.tile_id(3, x, y) for x in range(8) for y in range(8)} == set(range(21, 85))


@pytest.mark.parametrize("leaves", [False, True])
def test_a_tile_is_read_by_itself(tmp_path, leaves):
    tiles = {(3, x, y): f"{x},{y}".encode() * (x + 1) for x in range(4) for y in range(3)}
    server = Server({"a.pmtiles": file(tiles, leaves=leaves)})
    f = opened(tmp_path, server)
    assert all(f.tile(*k) == v for k, v in tiles.items())
    assert f.tile(3, 7, 7) is None and f.tile(17, 0, 0) is None and f.tile(0, 0, 0) is None
    assert len(server.asked) == 1 + leaves + len(tiles)
    # Another build has the list, but not the front of the file: that says whether the list is still right.
    server.asked.clear()
    assert opened(tmp_path, server).tile(3, 1, 1) == b"1,11,1"
    assert len(server.asked) == 2


def test_a_run_of_the_same_tile_is_stored_once(tmp_path):
    rows = listed([(21, 4, 3, 0)])
    at = pmtiles.HEADER.size
    data = pmtiles.HEADER.pack(b"PMTiles", 3, at, len(rows), 0, 0, 0, 0, at + len(rows), 3, 4, 1, 1, 1, pmtiles.GZIP, 1, 4, 0,
                               9) + rows + b"sea"
    f = opened(tmp_path, Server({"a.pmtiles": data}))
    same = [(x, y) for x in range(8) for y in range(8) if f.tile(3, x, y)]
    assert len(same) == 4 and all(f.tile(3, *k) == b"sea" for k in same)


def test_what_isn_t_a_pmtiles_file_is_refused(tmp_path):
    server = Server({"a.pmtiles": b"<html>" + b" " * 500})
    with pytest.raises(ValueError, match="isn't a PMTiles file"):
        opened(tmp_path, server).tile(3, 1, 1)
    with pytest.raises(pmtiles.NotThere):
        opened(tmp_path, server, "none.pmtiles").tile(3, 1, 1)
    with pytest.raises(ValueError):
        pmtiles.entries(b"\x05\x01\x01")


def test_a_whole_file_sent_for_a_part_is_left_unread(tmp_path, monkeypatch):
    """Now and then the store answers with all of it, gigabytes, and the right thing when asked again."""
    class Whole(httpx.SyncByteStream):
        def __iter__(self):
            raise AssertionError("read")

    server = Server({"a.pmtiles": file({(3, 1, 1): b"tile"})})
    first = iter([httpx.Response(200, stream=Whole())])
    client = httpx.Client(transport=httpx.MockTransport(lambda request: next(first, None) or server(request)))
    waits = []
    monkeypatch.setattr(pmtiles.patience.time, "sleep", waits.append)
    assert pmtiles.PmTiles("https://tiles.test/a.pmtiles", tmp_path, client=client).tile(3, 1, 1) == b"tile" and len(waits) == 1


# -- heights ------------------------------------------------------------------------------------------------------------


def tile(z):
    """Heights as a tile's red, green and blue."""
    v = np.round((np.broadcast_to(z, (512, 512)) + 32768.0) * 256).astype(np.int64)
    out = io.BytesIO()
    Image.fromarray(np.stack([v >> 16, v >> 8 & 255, v & 255], axis=2).astype(np.uint8)).save(out, "PNG")
    return out.getvalue()


def test_a_tiles_colours_are_heights():
    slope = np.arange(512)[None, :] / 4 - 20.0
    assert np.abs(mapterhorn.heights(tile(slope)) - slope).max() < 0.003
    small = io.BytesIO()
    Image.new("RGB", (256, 256)).save(small, "PNG")
    with pytest.raises(ValueError, match="not 512 square"):
        mapterhorn.heights(small.getvalue())


ZOOM = 14
CELL = 2 * mapterhorn.HALF / (512 * 2 ** ZOOM)


def source(tmp_path, monkeypatch, tiles, **kw):
    """The heights of `tiles` in the squares of zoom 6 that hold them, on the tiles' own metres."""
    files = {}
    for (x, y), z in tiles.items():
        files.setdefault(f"6-{x >> 8}-{y >> 8}.pmtiles", {})[ZOOM, x, y] = tile(z)
    server = Server({name: file(held) for name, held in files.items()})
    real = pmtiles.PmTiles
    monkeypatch.setattr(mapterhorn, "PmTiles", lambda url, cache_dir, user_agent: real(url, cache_dir, client=server.client()))
    return mapterhorn.Mapterhorn(tmp_path, 3857, name="test", zoom=ZOOM, credit=CREDIT, base="https://tiles.test", **kw), server


def at(x, y):
    """The middle of a tile."""
    return -mapterhorn.HALF + (x + 0.5) * 512 * CELL, mapterhorn.HALF - (y + 0.5) * 512 * CELL


def test_heights_come_from_the_tiles_a_road_crosses_and_no_others(tmp_path, monkeypatch):
    src, server = source(tmp_path, monkeypatch, {(8191, 5000): 10.0, (8192, 5000): 30.0, (8193, 5000): 99.0})
    (x0, y), (x1, _) = at(8191, 5000), at(8192, 5000)
    line = [(x0, y), (x1, y)]
    src.load_corridor(line, 20.0)
    assert src.sample(np.array([x0, x1]), np.array([y, y])).tolist() == [10.0, 30.0]
    assert {name for name, _ in server.asked} == {"6-31-19.pmtiles", "6-32-19.pmtiles"}  # each side of a file's edge
    assert src.covers(0, 0, 1, 1) and src.attribution is CREDIT
    # Again, from the disk.
    n = len(server.asked)
    again = mapterhorn.Mapterhorn(tmp_path, 3857, name="test", zoom=ZOOM, credit=CREDIT, base="https://tiles.test")
    again.load_corridor(line, 20.0)
    assert again.sample(np.array([x0]), np.array([y])).tolist() == [10.0] and len(server.asked) == n


def test_where_there_is_no_tile_or_no_survey_there_is_no_height(tmp_path, monkeypatch):
    (x0, y), (x1, _) = at(8191, 5000), at(8192, 5000)
    src, server = source(tmp_path, monkeypatch, {(8191, 5000): 10.0})
    src.load_corridor([(x0, y), (x1, y)], 20.0)  # the second one's file isn't there at all
    assert src.sample(np.array([x0]), np.array([y]))[0] == 10.0 and np.isnan(src.sample(np.array([x1]), np.array([y]))[0])
    # A country's own bounds: a tile filled in from somewhere else isn't its survey.
    src, server = source(tmp_path / "b", monkeypatch, {(8191, 5000): 10.0, (8192, 5000): 30.0}, cover=lambda x, y: x < 0)
    src.load_corridor([(x0, y), (x1, y)], 20.0)
    got = src.sample(np.array([x0, x1]), np.array([y, y]))
    assert got[0] == 10.0 and np.isnan(got[1])
    server.asked.clear()
    assert src.load_corridor([(x1, y), (x1 + 50, y)], 20.0) is not None and not server.asked  # none of its ground


def test_a_tile_is_held_in_half_the_room_and_to_the_last_step():
    rng = np.random.default_rng(2)
    z = (300.0 + rng.integers(0, 65536, (512, 512)) / 256.0).astype(np.float32)
    held = mapterhorn.Packed.of(z)
    assert held.steps.nbytes == z.nbytes / 2
    r, c = rng.integers(0, 512, (2, 1000))
    assert np.array_equal(held[r, c], z[r, c].astype(float))
    # A cliff of 256 m, a hole, or a height between two steps: held as they are.
    for bad in (np.where(z == z.max(), z.min() + 256.0, z), np.where(z == z.max(), np.nan, z), np.where(z == z.max(), z - np.float32(1 / 1024), z)):
        assert mapterhorn.Packed.of(bad) is bad


def test_the_oldest_tiles_go_when_too_many_are_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(mapterhorn, "MOST_KEPT", 3 * (512 * 512 * 4 + 128))
    monkeypatch.setattr(mapterhorn, "LEAVE_FREE", 0)
    src, _ = source(tmp_path, monkeypatch, {(8191, 5000): 10.0, (8192, 5000): 30.0})
    src.cache.mkdir(parents=True, exist_ok=True)
    for k in range(4):
        np.save(src.cache / f"0_{k}.npy", np.zeros((512, 512), np.float32))
        os.utime(src.cache / f"0_{k}.npy", (k + 1.0, k + 1.0))
    (x0, y), (x1, _) = at(8191, 5000), at(8192, 5000)
    src.load_corridor([(x0, y), (x1, y)], 20.0)
    assert {p.name for p in src.cache.glob("*.npy")} == {"0_3.npy", "8191_5000.npy", "8192_5000.npy"}
    assert src.sample(np.array([x0, x1]), np.array([y, y])).tolist() == [10.0, 30.0]


def test_a_country_can_put_the_tiles_ground_in_its_true_place(tmp_path, monkeypatch):
    class East:
        def transform(self, x, y):
            return np.asarray(x) + 100 * CELL, np.asarray(y)

    slope = np.broadcast_to(np.arange(512)[None, :] * 0.5, (512, 512))
    src, _ = source(tmp_path, monkeypatch, {(8192, 5000): slope}, place=East())
    x, y = at(8192, 5000)
    src.load_corridor([(x, y), (x + 10, y)], 20.0)
    assert src.sample(np.array([x]), np.array([y]))[0] == pytest.approx((255.5 + 100) * 0.5, abs=0.01)


def test_only_the_owners_of_the_land_a_road_is_on_are_credited(tmp_path, monkeypatch):
    from pyproj import Transformer

    (x0, y), (x1, _) = at(8191, 5000), at(8192, 5000)
    lon, lat = Transformer.from_crs(3857, 4326, always_xy=True).transform([x0, x1], [y, y])
    west, east, far = (Attribution(dataset=f"{k}'s survey", holder=k, licence="CC BY 4.0", licence_url="https://example.org")
                       for k in ("West", "East", "Far"))
    between = (lon[0] + lon[1]) / 2
    parts = [(shapely.box(lon[0] - 1, lat[0] - 1, between, lat[0] + 1), west),
             (shapely.box(between, lat[0] - 1, lon[1] + 1, lat[0] + 1), east), (shapely.box(20, 20, 21, 21), far)]
    src, _ = source(tmp_path, monkeypatch, {(8191, 5000): 10.0, (8192, 5000): 30.0}, parts=parts)
    assert src.attributions[0] is CREDIT  # until a road is known
    src.load_corridor([(x0, y), (x1, y)], 20.0)
    assert src.attributions == (west, east, mapterhorn.TILES)
    src.load_corridor([(x0 - 3000.0, y), (x0, y)], 20.0)
    assert src.attributions == (west, mapterhorn.TILES)
    src.load_corridor([(x1, y), (x1 + 500.0, y)], 20.0)
    assert src.attributions == (east, mapterhorn.TILES)
