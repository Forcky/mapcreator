"""Read map tiles out of one big PMTiles file on a web server, a few at a time.

A PMTiles file (version 3: https://github.com/protomaps/PMTiles/blob/main/spec/v3/spec.md, public domain) holds every
tile of an area behind a list of where each one is. The list is a tree: the front of the file says where its root is, and
a root's entry is a tile or another part of the list. So a tile takes a request for the front, one or two for the list,
and one for itself.

Parts of the list are kept on disk by the file's ETag, so a build near the last one asks only for its tiles, and nothing
of an old list is used on a new file.
"""

from __future__ import annotations

import gzip
import hashlib
import struct
import threading
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np

from mapcreator.providers import cache, patience

FRONT_BYTES = 16384  # the header and the root of the list: the format keeps both in here
HEADER = struct.Struct("<7sB11Q6B")
GZIP, NONE = 2, 1  # how the list is packed
MOST_LEVELS = 4  # of the list


@dataclass(frozen=True)
class Head:
    etag: str
    root: tuple[int, int]
    leaves: int
    tiles: int
    packed: int
    zooms: tuple[int, int]


class NotThere(LookupError):
    """There's no such file."""


def tile_id(z: int, x: int, y: int) -> int:
    """A tile's number: all the coarser zooms' first, then along a Hilbert curve."""
    at, n = (4 ** z - 1) // 3, 2 ** z
    s = n // 2
    while s:
        rx, ry = int(bool(x & s)), int(bool(y & s))
        at += s * s * ((3 * rx) ^ ry)
        if not ry:
            if rx:
                x, y = n - 1 - x, n - 1 - y
            x, y = y, x
        s //= 2
    return at


def entries(data: bytes) -> np.ndarray:
    """A part of the list as rows of first tile, how many tiles run on from it, length and offset; a run of 0 is another
    part of the list."""
    values, value, shift = [], 0, 0
    for byte in data:
        value |= (byte & 0x7F) << shift
        shift += 7
        if byte < 0x80:
            values.append(value)
            value = shift = 0
    n = values[0]
    if len(values) != 1 + 4 * n:
        raise ValueError("not a PMTiles list")
    first, runs, lengths, offsets = np.array(values[1:], dtype=np.int64).reshape(4, n)
    out = np.empty((n, 4), dtype=np.int64)
    out[:, 0], out[:, 1], out[:, 2] = np.cumsum(first), runs, lengths
    follows = 0
    for i, (offset, length) in enumerate(zip(offsets.tolist(), lengths.tolist())):
        at = follows if offset == 0 and i else offset - 1
        out[i, 3] = at
        follows = at + length
    return out


class PmTiles:
    """One file. `tile` gives a tile's bytes as they're stored, or None where the file has none."""

    def __init__(self, url: str, cache_dir: Path, *, user_agent: str = "mapcreator", client: httpx.Client | None = None):
        self.url, self._agent = url, user_agent
        self._dir = Path(cache_dir) / "pmtiles" / hashlib.sha256(url.encode()).hexdigest()[:12]
        self._client = client or httpx.Client(follow_redirects=True)
        self._head: Head | None = None
        self._lists: dict[tuple[int, int], np.ndarray] = {}
        self._lock = threading.Lock()

    def _read(self, offset: int, length: int) -> httpx.Response:
        headers = {"Range": f"bytes={offset}-{offset + length - 1}", "User-Agent": self._agent,
                   "Accept-Encoding": "identity"}
        if self._head is not None and self._head.etag:
            headers["If-Match"] = self._head.etag

        def send(timeout: float) -> httpx.Response:
            with self._client.stream("GET", self.url, headers=headers, timeout=timeout) as r:
                if r.status_code == 404:
                    raise NotThere(self.url)
                if r.status_code == 206:  # anything else could be the whole file, of many gigabytes: it's left unread
                    r.read()
            return r

        def whole(r: httpx.Response) -> httpx.Response:
            if r.status_code != 206:
                raise RuntimeError(f"{self.url} answered {r.status_code} to a request for a part of it")
            return r

        return patience.ask(self.url, send, whole)

    def head(self) -> Head:
        with self._lock:
            if self._head is None:
                r = self._read(0, FRONT_BYTES)
                name, version, root, root_len, _, _, leaves, _, tiles, _, _, _, _, _, packed, _, _, low, high = (
                    HEADER.unpack(r.content[:HEADER.size]))
                if name != b"PMTiles" or version != 3 or packed not in (GZIP, NONE) or root + root_len > len(r.content):
                    raise ValueError(f"{self.url} isn't a PMTiles file this can read")
                head = Head(r.headers.get("etag", ""), (root, root_len), leaves, tiles, packed, (low, high))
                self._lists[head.root] = self._unpack(head, r.content[root:root + root_len])
                self._head = head
            return self._head

    @staticmethod
    def _unpack(head: Head, data: bytes) -> np.ndarray:
        return entries(gzip.decompress(data) if head.packed == GZIP else data)

    def _list(self, at: tuple[int, int]) -> np.ndarray:
        with self._lock:
            if at in self._lists:
                return self._lists[at]
        head = self._head
        path = self._dir / hashlib.sha256(head.etag.encode()).hexdigest()[:12] / f"{at[0]}_{at[1]}.npy"
        found = None
        if head.etag and path.exists():
            try:
                found = np.load(path)
            except (OSError, ValueError, EOFError):
                pass  # cut short: ask for it again
        if found is None:
            found = self._unpack(head, self._read(*at).content)
            if head.etag:
                cache.save_npy(path, found)
        with self._lock:
            self._lists[at] = found
        return found

    def tile(self, z: int, x: int, y: int) -> bytes | None:
        head = self.head()
        if not head.zooms[0] <= z <= head.zooms[1]:
            return None
        wanted, at = tile_id(z, x, y), head.root
        for _ in range(MOST_LEVELS):
            found = self._list(at)
            i = int(np.searchsorted(found[:, 0], wanted, side="right")) - 1
            if i < 0:
                return None
            first, run, length, offset = found[i].tolist()
            if run:
                return self._read(head.tiles + offset, length).content if wanted < first + run else None
            at = (head.leaves + offset, length)
        raise ValueError(f"{self.url}: its list goes too deep")
