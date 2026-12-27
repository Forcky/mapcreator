"""Shared test set-up."""

import pytest

from mapcreator.providers.osm import overpass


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
