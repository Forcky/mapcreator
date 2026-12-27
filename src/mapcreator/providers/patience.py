"""How long a build waits for a site that isn't answering, or takes minutes over it.

A build asks the states' map servers for a dozen things (parcels, trees, landmarks, buildings), each in several requests,
and each request was made up to four times, 90 s at most each time. With one server down that added up: a 6 km road in
Melbourne took ten minutes on 27 Dec 2026, nine of them spent asking Victoria's server for trees it never sent. Every one
of these sources can be done without, and the track says so in its log.

So a site is waited for once, whatever is asked of it: when nothing it has been asked, twice at least, has been answered
for GIVE_UP_S, the request fails, and so does every later one to that site, at once, for ASK_AGAIN_S. An answer of any
kind but a server error starts the count again.

A site can also be up and take a minute or more over every answer. Later the same evening the same server took over 90 s
for one square kilometre of trees, a road through Melbourne asks for dozens, and a build that takes three minutes took
sixteen. So each site has TOTAL_S in all, answers or not: the time there was something under way with it, counted once
however many requests run side by side. After that it's given up on in the same way. A healthy one needs a few seconds.
What it did send is in the cache, so the same road built again later gets further. A build's two processes
(`pipeline.beside`) each count for themselves, but the second starts out knowing what the first has given up on.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TypeVar
from urllib.parse import urlsplit

import httpx

from mapcreator.providers import refused

log = logging.getLogger(__name__)

GIVE_UP_S = 90.0
LEAST_S = 30.0  # a request made late in that time still has this long to be answered
ASK_AGAIN_S = 600.0
TOTAL_S = 120.0  # that the requests to a site may take a process, all told

T = TypeVar("T")
_lock = threading.Lock()
# A site, when the first request of an unbroken run of failures was made, and how many have failed.
_failing: dict[str, tuple[float, int]] = {}
_given_up: dict[str, float] = {}  # ...and when it was given up on
_under_way: dict[str, tuple[int, float]] = {}  # how many callers are asking a site now, and since when any has been
_spent: dict[str, float] = {}  # ...and how long there was one before that


class NotAnswering(httpx.TransportError):
    """The site has been given up on, and wasn't asked."""


def ask(url: str, send: Callable[[float], httpx.Response], read: Callable[[httpx.Response], T], *, tries: int = 4,
        timeout_s: float = 90.0, wait_s: float = 5.0) -> T:
    """`read` of the answer to `send(timeout)`, a request to `url`, made up to `tries` times, `wait_s` apart and longer
    each time. `read` raises a ValueError or a RuntimeError for an answer that's no good, which is asked for again."""
    with _asking(url):
        for attempt in range(tries):
            began = time.monotonic()
            limit = min(timeout_s, _left(url, began))
            try:
                answer = send(limit)
                answer.raise_for_status()
                got = read(answer)
                _answered(url)
                return got
            except (httpx.HTTPError, ValueError, RuntimeError) as e:
                over = refused.by_proxy(e)
                if _no_answer(e):
                    over = _failed(url, began)
                elif not over:
                    _answered(url)
                if over or attempt == tries - 1:
                    raise
                time.sleep(wait_s * (attempt + 1))
    raise AssertionError("unreachable")


def get(url: str, *, params: dict, headers: dict, timeout: float) -> httpx.Response:
    """`httpx.get`, with `timeout` for the whole answer. httpx's own is for each wait on the network, so it never ends an
    answer that comes a little at a time."""
    ends = time.monotonic() + timeout
    with httpx.stream("GET", url, params=params, headers=headers, timeout=timeout) as r:
        body = bytearray()
        for piece in r.iter_bytes():
            body += piece
            if time.monotonic() > ends:
                raise httpx.ReadTimeout(f"the answer was still coming after {timeout:.0f} s", request=r.request)
    # The body is unpacked by now, so what the headers say of how it was sent no longer holds.
    kept = [(k, v) for k, v in r.headers.multi_items()
            if k.lower() not in ("content-encoding", "content-length", "transfer-encoding")]
    return httpx.Response(r.status_code, headers=kept, content=bytes(body), request=r.request)


def given_up() -> dict[str, float]:
    """The sites given up on, and how many seconds ago: for another process's `give_up_on`."""
    now = time.monotonic()
    with _lock:
        return {site: now - since for site, since in _given_up.items()}


def give_up_on(sites: dict[str, float]) -> None:
    """Don't ask these sites, as another process has just waited for them (its `given_up`)."""
    now = time.monotonic()
    with _lock:
        _given_up.update({site: now - ago for site, ago in sites.items()})


def forget() -> None:
    """Start afresh with every site."""
    with _lock:
        for known in (_failing, _given_up, _under_way, _spent):
            known.clear()


@contextmanager
def _asking(url: str) -> Iterator[None]:
    """Counts the time towards the site's TOTAL_S."""
    site = _site(url)
    with _lock:
        n, since = _under_way.get(site, (0, 0.0))
        _under_way[site] = n + 1, since if n else time.monotonic()
    try:
        yield
    finally:
        with _lock:
            n, since = _under_way.pop(site, (0, 0.0))
            if n > 1:
                _under_way[site] = n - 1, since
            elif n:
                _spent[site] = _spent.get(site, 0.0) + time.monotonic() - since


def _site(url: str) -> str:
    return urlsplit(url).netloc


def _no_answer(e: Exception) -> bool:
    if isinstance(e, httpx.HTTPStatusError):
        return e.response.status_code >= 500
    return isinstance(e, httpx.HTTPError) and not refused.by_proxy(e)


def _left(url: str, now: float) -> float:
    """How long a request to the site may take, or `NotAnswering`."""
    site = _site(url)
    with _lock:
        since = _given_up.get(site)
        if since is not None:
            if now - since < ASK_AGAIN_S:
                raise NotAnswering(f"{site} has been given up on; not asked again")
            del _given_up[site]
            _failing.pop(site, None)
            _spent.pop(site, None)
            if site in _under_way:
                _under_way[site] = _under_way[site][0], now
        n, asking_since = _under_way.get(site, (0, now))
        spent = _spent.get(site, 0.0) + (now - asking_since if n else 0.0)
        if spent < TOTAL_S:
            first, _ = _failing.get(site, (None, 0))
            silence = float("inf") if first is None else GIVE_UP_S - (now - first)
            return max(min(silence, TOTAL_S - spent), LEAST_S)
        _given_up[site] = now
    log.warning("%s has taken %.0f s in all; going on without the rest of what it has", site, spent)
    raise NotAnswering(f"{site} has taken {spent:.0f} s in all; not asked again")


def _answered(url: str) -> None:
    with _lock:
        _failing.pop(_site(url), None)


def _failed(url: str, began: float) -> bool:
    """Note a request that wasn't answered; whether the site is given up on."""
    site = _site(url)
    now = time.monotonic()
    with _lock:
        first, times = _failing.get(site, (began, 0))
        first, times = min(first, began), times + 1
        _failing[site] = first, times
        if now - first < GIVE_UP_S or times < 2:
            return False
        if site in _given_up:
            return True
        _given_up[site] = now
    log.warning("%s hasn't answered for %.0f s; going on without what it has", site, now - first)
    return True
