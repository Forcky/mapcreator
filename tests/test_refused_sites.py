"""A site the proxy won't let this machine reach is asked once; one the proxy couldn't get through to, again."""

from __future__ import annotations

import httpx
import pytest

from mapcreator import config
from mapcreator.providers import parcels, patience, refused, road_points, tiled
from mapcreator.providers.base import OSM

REFUSED, NO_ANSWER = "403 Forbidden", "502 Bad Gateway"
POST = road_points._post  # the real one: `conftest` puts a stub in its place for each test


class Proxy:
    """Answers every request with `answer`, and counts them."""

    def __init__(self, answer: str):
        self.answer, self.asked = answer, 0

    def __call__(self, *a, **kw):
        self.asked += 1
        raise httpx.ProxyError(self.answer)


def heights(proxy, settings, monkeypatch):
    tiled.TiledDem(settings.cache_dir, 28355, name="somewhere", crs=28355, cell=5.0, tile=500.0, fetch=proxy,
                   resolution_m=5.0, attribution=OSM)._tile((1000, 10500))


def land_parcels(proxy, settings, monkeypatch):
    monkeypatch.setattr(patience, "get", proxy)
    parcels.arcgis_features("https://example.org/0", (0, 0, 100, 100), 28356, "kind", settings, cache="lots", page=10)


def points(proxy, settings, monkeypatch):
    monkeypatch.setattr(httpx, "post", proxy)
    POST("https://example.org/0/query", {}, settings)


@pytest.mark.parametrize("ask, module, tries", [(heights, tiled, tiled.FETCH_TRIES), (land_parcels, patience, 4),
                                                (points, patience, road_points.TRIES)])
def test_a_refused_site_is_asked_once_and_an_unanswered_one_again(ask, module, tries, tmp_path, monkeypatch):
    monkeypatch.setenv("MAPCREATOR_CACHE_DIR", str(tmp_path / "cache"))
    waits = []
    monkeypatch.setattr(module.time, "sleep", waits.append)
    for answer, asked in ((REFUSED, 1), (NO_ANSWER, tries)):
        proxy = Proxy(answer)
        waits.clear()
        with pytest.raises(httpx.ProxyError):
            ask(proxy, config.load(), monkeypatch)
        assert (proxy.asked, len(waits)) == (asked, asked - 1)


def test_only_the_proxys_own_refusal_counts():
    request = httpx.Request("GET", "https://example.org/")
    said_no = httpx.HTTPStatusError("403 Forbidden", request=request, response=httpx.Response(403, request=request))
    assert refused.by_proxy(httpx.ProxyError(REFUSED))
    assert not any(map(refused.by_proxy, (httpx.ProxyError(NO_ANSWER), httpx.ConnectTimeout("403"), said_no)))
