"""How long a build waits for a site that isn't answering.

A build asks the states' map servers for a dozen things (parcels, trees, landmarks, buildings), each in several requests,
and each request was made up to four times, 90 s at most each time. With one server down that added up: a 6 km road in
Melbourne took ten minutes on 27 Dec 2026, nine of them spent asking Victoria's server for trees it never sent. Every one
of these sources can be done without, and the track says so in its log.

So a site is waited for once, whatever is asked of it: when nothing it has been asked, twice at least, has been answered
for GIVE_UP_S, the request fails, and so does every later one to that site, at once, for ASK_AGAIN_S. An answer of any kind but a server
error starts the count again, so a slow site is never given up on while it answers.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import TypeVar
from urllib.parse import urlsplit

import httpx

from mapcreator.providers import refused

log = logging.getLogger(__name__)

GIVE_UP_S = 90.0
LEAST_S = 30.0  # a request made late in that time still has this long to be answered
ASK_AGAIN_S = 600.0

T = TypeVar("T")
_lock = threading.Lock()
# A site, when the first request of an unbroken run of failures was made, and how many have failed.
_failing: dict[str, tuple[float, int]] = {}
_given_up: dict[str, float] = {}  # ...and when it was given up on


class NotAnswering(httpx.TransportError):
    """The site has been given up on, and wasn't asked."""


def ask(url: str, send: Callable[[float], httpx.Response], read: Callable[[httpx.Response], T], *, tries: int = 4,
        timeout_s: float = 90.0, wait_s: float = 5.0) -> T:
    """`read` of the answer to `send(timeout)`, a request to `url`, made up to `tries` times, `wait_s` apart and longer
    each time. `read` raises a ValueError or a RuntimeError for an answer that's no good, which is asked for again."""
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


def forget() -> None:
    """Start afresh with every site."""
    with _lock:
        _failing.clear()
        _given_up.clear()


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
                raise NotAnswering(f"{site} isn't answering; not asked again")
            del _given_up[site]
            _failing.pop(site, None)
        first, _ = _failing.get(site, (None, 0))
    return float("inf") if first is None else max(GIVE_UP_S - (now - first), LEAST_S)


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
