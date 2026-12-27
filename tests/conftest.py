"""Shared test set-up."""

import os
import socket

import pytest

from mapcreator.providers.osm import overpass


HERE = ("localhost", "127.0.0.1", "::1", "", None)  # hosts a test may connect to: its own server
PROXIES = [f(name) for name in ("http_proxy", "https_proxy", "all_proxy") for f in (str.lower, str.upper)]


class _Outside:
    """What the running test asked another machine for, by host; and whether it may (`network` tests)."""

    def __init__(self):
        self.asked: list[str] = []
        self.allowed = False
        self.proxies = {name: os.environ[name] for name in PROXIES if name in os.environ}

    def may(self, host) -> bool:
        return self.allowed or host in HERE

    def refuse(self, host):
        self.asked.append(str(host))
        raise ConnectionRefusedError(f"{host}: no test reaches another machine (tests/conftest.py)")


@pytest.fixture(scope="session", autouse=True)
def _outside():
    """No test reaches another machine: a public server that's down or busy would fail a change that's fine (NSW's land
    parcels did on 27 Dec 2026), and the tests would ask it on every push. Python's own connections are refused and
    noted (`_offline`); GDAL's go to a proxy that isn't there."""
    outside = _Outside()
    look_up, connect = socket.getaddrinfo, socket.socket.connect

    def look_up_here(host, *args, **kw):
        name = host.decode() if isinstance(host, bytes) else host
        return look_up(host, *args, **kw) if outside.may(name) else outside.refuse(name)

    def connect_here(self, address):
        if isinstance(address, tuple) and not outside.may(address[0]):
            outside.refuse(address[0])
        return connect(self, address)

    with pytest.MonkeyPatch.context() as patch:
        for name in PROXIES:  # or every request would only seem to ask for the proxy
            patch.delenv(name, raising=False)
        patch.setenv("GDAL_HTTP_PROXY", "127.0.0.1:9")
        patch.setattr(socket, "getaddrinfo", look_up_here)
        patch.setattr(socket.socket, "connect", connect_here)
        yield outside


@pytest.fixture(autouse=True)
def _offline(request, _outside, monkeypatch):
    """A test that asks another machine for anything fails, even where the code under test carries on without it: stub
    the provider's request instead. A test marked `network` may ask."""
    if request.node.get_closest_marker("network"):
        for name, value in _outside.proxies.items():
            monkeypatch.setenv(name, value)
        monkeypatch.delenv("GDAL_HTTP_PROXY")
        _outside.allowed = True
        yield
        _outside.allowed = False
        return
    _outside.asked.clear()
    yield
    if _outside.asked:
        pytest.fail(f"this test asked another machine ({', '.join(sorted(set(_outside.asked)))}): stub the provider's "
                    "request", pytrace=False)


def _no_public_overpass(query, settings):
    raise AssertionError("a test asked the public Overpass server: stub `overpass.fetch` (or the provider) instead")


@pytest.fixture(autouse=True)
def _offline_overpass(monkeypatch):
    """No test reaches the public Overpass server: it is slow, it hangs when busy, and its answers change.
    A test that needs Overpass answers stubs `overpass.fetch` or `overpass._post` itself."""
    monkeypatch.setattr(overpass, "_post", _no_public_overpass)


@pytest.fixture(autouse=True)
def _offline_level_crossings(monkeypatch):
    """Nor theLIST for its railway crossings: a test that needs one stubs `level_crossings._fetch` or `httpx` itself."""
    from mapcreator.providers.tas_list import level_crossings

    monkeypatch.setattr(level_crossings, "records", lambda bbox, settings: [])


@pytest.fixture(autouse=True)
def _offline_road_points(monkeypatch):
    """Nor a state's server for its gates, cattle grids and fords: a test that needs one stubs `road_points._post`."""
    from mapcreator.providers import road_points

    def refuse(url, form, settings):
        raise road_points.ServiceError("a test asked a state's server for its road points: stub `road_points._post`")

    monkeypatch.setattr(road_points, "_post", refuse)


@pytest.fixture(autouse=True)
def _every_site_answers():
    """Each test starts with no site given up on (`providers.patience`)."""
    from mapcreator.providers import patience

    patience.forget()


@pytest.fixture(autouse=True)
def _fresh_corridor_memo():
    """Each test reads its own mirrors: nothing a test loaded through `providers.corridor_memo` reaches the next."""
    from mapcreator.providers import corridor_memo

    corridor_memo.clear()
    yield
    corridor_memo.clear()
