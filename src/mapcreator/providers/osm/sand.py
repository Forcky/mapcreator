"""OpenStreetMap's beaches and sand (ODbL), from the local index.

The index keeps `natural=beach`, `sand` and more as "bare_ground" areas (`features.KINDS`). Australia has 7,815 beaches and
28,046 other areas of sand (14 Dec 2026): golf bunkers, dunes, river beds. Half the beaches say what they're made of
(`surface`), 99 in 100 of those sand; one of pebbles or rock isn't given."""

from __future__ import annotations

from mapcreator.core.sand import Sand
from mapcreator.providers.osm import features

SANDY = frozenset({"", "sand", "fine_sand", "rough_sand", "dirt/sand", "unpaved"})


def sand(settings, bbox: tuple[float, float, float, float], epsg: int) -> list[Sand]:
    """The beaches and sand crossing `bbox` (EPSG:`epsg`). An index from before they were kept raises
    `index.IndexUnavailable` (`features.query`)."""
    return [Sand(f.shape, f.tags["natural"] == "beach") for f in features.query(settings.osm_index, "bare_ground", bbox, epsg)
            if f.tags.get("natural") in ("beach", "sand") and f.tags.get("surface", "").strip().lower() in SANDY]
