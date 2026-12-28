"""OpenStreetMap's playgrounds (ODbL), from the local index: their outlines, or a point, and what their ground is.

The index keeps `leisure=playground` (`features.KINDS`): 22,385 in Australia (14 Dec 2026), 6,952 of them only a point. Only
those in the open and on the ground are given."""

from __future__ import annotations

from mapcreator.core.playgrounds import BARK, GRASS, RUBBER, SAND, Playground
from mapcreator.providers.osm import features
from mapcreator.providers.osm.car_parks import ASPHALT, CONCRETE, GONE

SANDY = frozenset({"sand", "fine_sand", "rough_sand"})
LOOSE = frozenset({"woodchips", "wood_chips", "bark", "bark_mulch", "mulch", "gravel", "fine_gravel", "pebblestone", "dirt",
                   "earth", "ground", "unpaved", "compacted", "tanbark", "tan_bark", "barkchip", "wood"})
SOFT = frozenset({"rubber", "rubbercrumb", "tartan", "acrylic", "plastic", "softfall", "soft_fall", "synthetic"})
GREEN = frozenset({"grass", "grass_paver", "artificial_turf", "turf"})


def ground_of(tags: dict) -> str:
    """A playground's ground (`core.playgrounds`), "" where OSM doesn't say. A hard one is drawn as rubber is, painted."""
    surface = tags.get("surface", "").split(";")[0].strip().lower()
    for words, ground in ((SANDY, SAND), (LOOSE, BARK), (SOFT | ASPHALT | CONCRETE, RUBBER), (GREEN, GRASS)):
        if surface in words:
            return ground
    return ""


def playgrounds(settings, bbox: tuple[float, float, float, float], epsg: int) -> list[Playground]:
    """The playgrounds crossing `bbox` (EPSG:`epsg`). An index from before they were kept raises `index.IndexUnavailable`
    (`features.query`). One mapped as a roof or a building is drawn as that."""
    out = []
    for f in features.query(settings.osm_index, "playground", bbox, epsg):
        t = f.tags
        if (t.get("building", "no") != "no" or t.get("indoor", "no") != "no" or t.get("tunnel", "no") != "no"
                or t.get("location", "outdoor") not in ("outdoor", "surface", "overground")
                or t.get("layer", "0").lstrip("+") not in ("0", "") or t.get("level", "0") not in ("0", "")
                or any(t.get(k, "no") != "no" for k in GONE)):
            continue
        out.append(Playground(f.shape, ground_of(t), t.get("covered", "no") not in ("no", "")))
    return out
