"""The ACT's speed zones as `regions` asks a state for them, from the ACT's own mirror (`providers.act.assets`)."""

from __future__ import annotations

from mapcreator.providers.act import assets

ATTRIBUTION = assets.ZONES_ATTRIBUTION


def read(path, bbox, epsg: int):
    """The mirror's zones meeting `bbox` (in `epsg`), their lines in `epsg`."""
    return assets.speed_zones(path, bbox, epsg)
