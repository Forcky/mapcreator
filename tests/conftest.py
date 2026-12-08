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
