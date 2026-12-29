"""A build waits for a site that isn't answering once, not once for each thing it asks, and two minutes in all for one
that's slow."""

from __future__ import annotations

import gzip
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from mapcreator import config
from mapcreator.providers import parcels, patience
from mapcreator.providers.vic import town_trees

URL = "https://maps.example.org/wfs"


class Site:
    """A server that takes `takes_s` over each answer, on a clock of its own: `answers` in turn (a status), the last one
    for good; None is no answer at all, so the request runs to its limit."""

    def __init__(self, monkeypatch, *answers, takes_s=0.0):
        self.now, self.answers, self.takes_s, self.asked = 1000.0, list(answers), takes_s, []
        monkeypatch.setattr(patience.time, "monotonic", lambda: self.now)
        monkeypatch.setattr(patience.time, "sleep", self.wait)

    def wait(self, s):
        self.now += s

    def send(self, limit, url=URL):
        self.asked.append(limit)
        status = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        request = httpx.Request("GET", url)
        if status is None or self.takes_s > limit:
            self.now += limit
            raise httpx.ReadTimeout("timed out", request=request)
        self.now += self.takes_s
        return httpx.Response(status, request=request, json={"features": []})


def ask(site, url=URL, **kw):
    return patience.ask(url, site.send, lambda r: r.json(), **kw)


def test_a_site_that_never_answers_costs_a_build_two_minutes_however_much_is_asked(monkeypatch):
    site = Site(monkeypatch, None)
    began = site.now
    for _ in range(12):
        with pytest.raises(httpx.TransportError):
            ask(site)
    assert site.asked == [90.0, patience.LEAST_S] and site.now - began <= 125


def test_a_gateway_that_gives_up_after_a_minute_is_asked_twice(monkeypatch):
    """Victoria's server on 27 Dec 2026: 504 after 60 s, for every tile of its trees, then its landmarks and parcels."""
    site = Site(monkeypatch, 504, takes_s=60.0)
    began = site.now
    with pytest.raises(httpx.HTTPError):
        ask(site)
    for _ in range(12):
        with pytest.raises(patience.NotAnswering):
            ask(site)
    assert len(site.asked) == 2 and site.now - began <= 100


def test_a_short_fault_is_still_asked_again(monkeypatch):
    site = Site(monkeypatch, 503, 503, 200)
    assert ask(site) == {"features": []}
    assert len(site.asked) == 3
    assert not patience._failing


def test_a_slow_site_that_answers_is_given_up_on_once_it_has_had_two_minutes_in_all(monkeypatch):
    """Victoria's server on 27 Dec 2026, a little later: every tile of its trees, but a minute or more for each."""
    site = Site(monkeypatch, 200, takes_s=50.0)
    began, got = site.now, 0
    for _ in range(12):
        try:
            assert ask(site) == {"features": []}
            got += 1
        except patience.NotAnswering:
            pass
    assert got == 2 and len(site.asked) == 3 and site.now - began <= patience.TOTAL_S + patience.LEAST_S
    site.now += patience.ASK_AGAIN_S
    assert ask(site) == {"features": []}  # its two minutes start again too


def test_a_healthy_site_is_asked_for_everything(monkeypatch):
    site = Site(monkeypatch, 200, takes_s=0.5)
    for _ in range(200):
        assert ask(site) == {"features": []}
        site.now += 5.0  # what the build does in between doesn't count


def test_requests_side_by_side_count_once(monkeypatch):
    site = Site(monkeypatch, 200, takes_s=0.0)
    with patience._asking(URL):
        site.now += 10.0
        with patience._asking(URL + "?tile=2"):
            site.now += 20.0
        site.now += 5.0
        assert patience._left(URL, site.now) == patience.TOTAL_S - 35.0
        assert patience._left("https://other.example.org/", site.now) == patience.TOTAL_S
    site.now += 500.0
    assert patience._left(URL, site.now) == patience.TOTAL_S - 35.0


def test_another_site_is_asked_as_usual_and_the_first_again_later(monkeypatch):
    site = Site(monkeypatch, None)
    with pytest.raises(httpx.TransportError):
        ask(site)
    site.answers = [200]
    assert ask(site, "https://other.example.org/wfs") == {"features": []}
    with pytest.raises(patience.NotAnswering):
        ask(site)
    site.now += patience.ASK_AGAIN_S
    assert ask(site) == {"features": []}


def test_an_answer_thats_no_good_is_asked_for_again_but_isnt_silence(monkeypatch):
    site = Site(monkeypatch, 400)
    with pytest.raises(httpx.HTTPStatusError):
        ask(site)
    assert len(site.asked) == 4 and not patience._failing

    site = Site(monkeypatch, 200)
    with pytest.raises(RuntimeError):
        patience.ask(URL, site.send, lambda r: (_ for _ in ()).throw(RuntimeError("no features")), tries=3)
    assert len(site.asked) == 3 and not patience._failing


def test_trees_landmarks_and_parcels_of_one_state_share_the_wait(monkeypatch, tmp_path):
    monkeypatch.setenv("MAPCREATOR_CACHE_DIR", str(tmp_path / "cache"))
    site = Site(monkeypatch, None)
    monkeypatch.setattr(patience, "get", lambda url, *, timeout, **kw: site.send(timeout, url))
    settings = config.load()
    for name in ("trees", "landmarks", "parcels"):
        with pytest.raises(httpx.TransportError):
            parcels.wfs_features(URL, name, (0, 0, 100, 100), 28355, "geom", settings, cache=name, page=10,
                                 sort_by="id")
    assert len(site.asked) == 2


ANSWER = {"features": [{"properties": {"pfi": "1"}, "geometry": None}], "numberMatched": 1}


class Trickle:
    """A real server on this machine. While `slow`, it sends its answer a byte at a time and would take a minute."""

    def __init__(self):
        self.slow, self.asked = False, 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                outer.asked += 1
                body = gzip.compress(json.dumps(ANSWER).encode())
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Encoding", "gzip")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                try:
                    for i in range(len(body)):
                        self.wfile.write(body[i:i + 1])
                        if outer.slow:
                            self.wfile.flush()
                            time.sleep(60.0 / len(body))
                except OSError:
                    pass  # the build hung up

            def log_message(self, *a):
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.http.server_address[1]}/wfs"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()


@pytest.fixture
def server(monkeypatch):
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "127.0.0.1")
    s = Trickle()
    yield s
    s.http.shutdown()
    s.http.server_close()


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("MAPCREATOR_CACHE_DIR", str(tmp_path / "cache"))
    return config.load()


def test_an_answer_that_only_trickles_in_is_dropped_and_what_came_before_is_kept(server, settings, monkeypatch):
    def lots(x):
        return parcels.wfs_features(server.url, "parcels", (x, 0, x + 100, 100), 28355, "pfi", settings, cache="lots",
                                    page=10, sort_by="pfi")

    assert lots(0) == ANSWER["features"]
    patience.forget()  # on a busy computer that alone can take longer than what follows allows
    monkeypatch.setattr(patience, "TOTAL_S", 0.5)
    monkeypatch.setattr(patience, "LEAST_S", 0.2)
    server.slow, began = True, time.monotonic()
    with pytest.raises(patience.NotAnswering, match="has taken"):
        lots(1000)
    assert time.monotonic() - began < 10.0 and server.asked == 2
    server.slow = False
    with pytest.raises(patience.NotAnswering, match="given up on"):
        lots(2000)
    assert server.asked == 2 and lots(0) == ANSWER["features"]


def test_a_slow_site_gives_up_all_of_a_roads_tiles_together(server, settings, monkeypatch):
    monkeypatch.setattr(patience, "TOTAL_S", 0.5)
    monkeypatch.setattr(patience, "LEAST_S", 0.2)
    monkeypatch.setattr(town_trees, "URL", server.url)
    monkeypatch.setattr(town_trees, "tiles", lambda *a: [(k, 0) for k in range(60)])
    server.slow, began = True, time.monotonic()
    with pytest.raises(patience.NotAnswering):
        town_trees.trees([(0.0, 0.0), (1.0, 0.0)], 100.0, 28355, settings)
    assert time.monotonic() - began < 15.0 and server.asked <= town_trees.FETCH_WORKERS
