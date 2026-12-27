"""A build waits for a site that isn't answering once, not once for each thing it asks."""

from __future__ import annotations

import httpx
import pytest

from mapcreator import config
from mapcreator.providers import parcels, patience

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


def test_a_slow_site_that_answers_is_never_given_up_on(monkeypatch):
    site = Site(monkeypatch, 200, takes_s=80.0)
    for _ in range(12):
        assert ask(site) == {"features": []}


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
    monkeypatch.setattr(httpx, "get", lambda url, *, timeout, **kw: site.send(timeout, url))
    settings = config.load()
    for name in ("trees", "landmarks", "parcels"):
        with pytest.raises(httpx.TransportError):
            parcels.wfs_features(URL, name, (0, 0, 100, 100), 28355, "geom", settings, cache=name, page=10,
                                 sort_by="id")
    assert len(site.asked) == 2
