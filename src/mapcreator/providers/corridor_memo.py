"""One read of each vegetation map's corridor per build, shared by whatever asks for it in one process.

The mesh and scenery stages both read NVIS, NSW's SVTM, Queensland's REs and TASVEG along the same centreline: the
trees out to 610 m (`core.reach.SCENERY_M` and 10 m), the ground classes out to 710 m (`core.reach.GROUND_M`). `shared`
loads each once, at the larger reach, and each stage takes its own part of it (`Nvis.subset`, `Svtm.subset`,
`RegionalEcosystems.subset`, `tasveg.communities(query_m=...)`), which is exactly what its own read used to give it. A
stage run on its own loads the same way, by itself.

One lock per key: the second caller waits for the first caller's load instead of reading the same file (or asking
theLIST) again, and never sees a half-loaded reader, since `load_corridor` fills the reader in place. What `shared`
returns is only read from afterwards. A load that fails isn't kept, so the next caller tries again, as it would
have on its own.

The two stages run side by side, each in a process of its own (`pipeline.runner`), and memory isn't shared between
processes: each loads for itself, which for a map on this machine's disk is a second read and no more. What has to be
downloaded, and is kept on disk, is still downloaded once (`shared(..., downloads_to=...)`): the second process waits
for the first and then finds it on disk.

It holds at most MAX_ENTRIES loads (the least recently used goes first), and `pipeline.runner` clears it when a
build's stages finish, so nothing is kept from one job to the next.
"""

from __future__ import annotations

import contextlib
import hashlib
import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterator
from pathlib import Path
from typing import TypeVar

import numpy as np

try:
    import fcntl
except ImportError:  # Windows: two processes may then download the same thing at once, which costs only time
    fcntl = None

T = TypeVar("T")

# A build keeps NVIS, SVTM, Queensland's REs and a few TASVEG pieces (one per 15 km of road); a 100 km road needs 7
# TASVEG pieces.
MAX_ENTRIES = 16


class _Entry:
    __slots__ = ("lock", "done", "value")

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.done = False
        self.value = None


_lock = threading.Lock()  # guards _entries itself, never held during a load
_entries: OrderedDict[Hashable, _Entry] = OrderedDict()


def corridor_key(centre_xy) -> str:
    """A key for a centreline: the same points give the same key (both stages read the profile stage's)."""
    xy = np.ascontiguousarray(centre_xy, dtype=np.float64)
    return hashlib.sha256(repr(xy.shape).encode() + xy.tobytes()).hexdigest()


def shared(key: Hashable, load: Callable[[], T], *, downloads_to: Path | None = None) -> T:
    """`load()`'s result, loaded once for `key` while it's held: a caller that comes while another is loading the
    same key waits for that load and gets its result. `downloads_to`: the cache folder, for a `load` that downloads
    what it doesn't find there, so that two processes don't ask a server for the same thing at once."""
    with _lock:
        entry = _entries.get(key)
        if entry is None:
            entry = _entries[key] = _Entry()
            while len(_entries) > MAX_ENTRIES:
                _entries.popitem(last=False)
        _entries.move_to_end(key)
    with entry.lock:
        if not entry.done:
            with _alone(key, downloads_to) if downloads_to is not None else contextlib.nullcontext():
                entry.value = load()  # raises past here, leaving the entry for the next caller to load
            entry.done = True
        return entry.value


@contextlib.contextmanager
def _alone(key: Hashable, cache_dir: Path) -> Iterator[None]:
    """Keeps other processes out for the same `key`. The system lets go of the lock if this process dies. A lock that
    can't be had costs only a second download."""
    with contextlib.ExitStack() as held:
        with contextlib.suppress(OSError):
            if fcntl is not None:
                path = cache_dir / "locks" / hashlib.sha256(repr(key).encode()).hexdigest()[:24]
                path.parent.mkdir(parents=True, exist_ok=True)
                file = held.enter_context(path.open("w"))
                fcntl.flock(file, fcntl.LOCK_EX)
                held.callback(path.unlink, missing_ok=True)
        yield


def clear() -> None:
    """Drop everything held (at the end of a build). A caller already holding an entry keeps its value."""
    with _lock:
        _entries.clear()


def held() -> int:
    """How many loads are held."""
    with _lock:
        return len(_entries)
