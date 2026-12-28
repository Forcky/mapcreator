"""OpenStreetMap's railway and tram platforms (ODbL), from the local index.

The index keeps them as "platform" features (`features.KINDS`, `railway=platform`): 6,875 in Australia, 1,000 of them for trams,
all but 440 mapped as areas (14 Dec 2026). Only two in the country say how high they are. One in five says what it's topped
with, and half say they have a shelter. Those far underground are left out here; which of the rest stand beside a track that's
drawn, `core.platforms` works out."""

from __future__ import annotations

from mapcreator.core import platforms as core
from mapcreator.providers.osm import features
from mapcreator.providers.osm.car_parks import GONE

CONCRETE = ("concrete", "concrete:plates", "paving_stones", "paved", "sett", "metal")


def _level(tags: dict) -> float | None:
    """The floor it's on, 0 for the ground's; None where the tags say more than one, or nonsense."""
    try:
        return max((float(tags.get(k, "0").lstrip("+") or 0) for k in ("layer", "level")), key=abs)
    except ValueError:
        return None


def platforms(settings, bbox: tuple[float, float, float, float], epsg: int, *, rail_rise_m: float = core.RAIL_RISE_M
              ) -> list[core.Found]:
    """The platforms in `bbox` (EPSG:`epsg`), `rail_rise_m` high beside a railway. An index from before they were kept raises
    `index.IndexUnavailable` (`features.query`)."""
    out = []
    for f in features.query(settings.osm_index, "platform", bbox, epsg):
        t = f.tags
        level = _level(t)
        if (level is None or abs(level) > 1 or t.get("location", "surface") in ("underground", "indoor") or f.shape.is_empty
                or any(t.get(k, "no") != "no" for k in ("tunnel", "bridge", *GONE))):
            continue
        tram = "yes" in (t.get("tram"), t.get("light_rail")) and t.get("train") != "yes"
        out.append(core.Found(f.shape, core.TRAM_RISE_M if tram else rail_rise_m, tram,
                              core.CONCRETE if t.get("surface") in CONCRETE else core.ASPHALT,
                              t.get("shelter") == "yes" or t.get("covered") in ("yes", "partial"), level))
    return out
