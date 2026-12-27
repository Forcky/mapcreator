"""OpenStreetMap's sports grounds (ODbL), from the local index: their outlines, sports and surfaces.

The index keeps `leisure=pitch` areas (`features.KINDS`). Of the 79,402 in Australia (14 Dec 2026), 74,256 say their sport.
Only those in the open and on the ground are given. The surface goes by `surface`, and by the sport where that isn't said
(`core.sports_grounds.USUAL`).
"""

from __future__ import annotations

from mapcreator.core.sports_grounds import BARE, COURT, GRASS, SEALED, TENNIS, Pitch
from mapcreator.core.sports_grounds import CONCRETE as SOLID
from mapcreator.providers.osm import features
from mapcreator.providers.osm.car_parks import ASPHALT, CONCRETE, GONE

GREEN = frozenset({"grass", "grass_paver"})
PAINTED = frozenset({"acrylic", "tartan", "artificial_turf", "hard", "hardcourt", "plexipave", "rubber", "plastic", "carpet",
                     "synthetic", "decoturf"})
LOOSE = frozenset({"clay", "dirt", "earth", "ground", "gravel", "fine_gravel", "compacted", "unpaved", "sand", "woodchips"})


def ground_of(tags: dict, sports: tuple[str, ...]) -> str:
    """A pitch's ground (`core.sports_grounds`), "" where OSM doesn't say."""
    surface = tags.get("surface", "").split(";")[0].strip().lower()
    if surface == "paved" and TENNIS in sports:
        return COURT  # a hard court, which is painted
    for words, ground in ((GREEN, GRASS), (PAINTED, COURT), (ASPHALT, SEALED), (CONCRETE, SOLID), (LOOSE, BARE)):
        if surface in words:
            return ground
    return ""


def sports_grounds(settings, bbox: tuple[float, float, float, float], epsg: int) -> list[Pitch]:
    """The pitches crossing `bbox` (EPSG:`epsg`). An index from before they were kept raises `index.IndexUnavailable`
    (`features.query`)."""
    out = []
    for f in features.query(settings.osm_index, "pitch", bbox, epsg):
        t = f.tags
        if (t.get("building", "no") != "no" or t.get("covered") == "yes" or t.get("indoor", "no") != "no"
                or t.get("location", "outdoor") not in ("outdoor", "surface", "overground")
                or t.get("layer", "0").lstrip("+") not in ("0", "") or any(t.get(k, "no") != "no" for k in GONE)):
            continue
        sports = tuple(s for part in t.get("sport", "").split(";") if (s := part.strip().lower().replace(" ", "_")))
        out.append(Pitch(f.shape, sports, ground_of(t, sports)))
    return out
