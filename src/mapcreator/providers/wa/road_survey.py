"""Western Australia's State roads as Main Roads WA records their surfacing: how wide the lanes and the sealed
shoulders are, and which sides have a kerb (`core.road_survey`).

**A database of its own beside OpenStreetMap,** never merged with it: `docs/data-sources.md`, "A road survey beside
OpenStreetMap". The road's line, tags and number of lanes stay OSM's.

**The dataset:** "Pavement and Surfacing State" (`providers.wa.main_roads`, CC BY 4.0, read 27 Dec 2026): 46,557 lengths
of State road, 20,057 km of carriageway, each with the measured width of its traffic lanes together, how many there are,
and each sealed shoulder's. State roads only: a council's road has none.

- **A lane's width** (`stretch`) is the lanes' width over Main Roads' own count of them, so it's measured and holds
  whatever number OSM gives the road. Outside LANE_M it isn't one lane's (a ramp, a single lane road, a turning bay
  counted in), and none is given. 92% of the length has one, and 71% of that is 3.5 m.
- **Sides** are left and right as the road's distances run, which is how the lines are drawn. Traffic on a divided
  road's right carriageway goes the other way, so that line is turned round and its sides with it: the wider shoulder,
  the outer one, is then on the traffic's left for 85% of those that differ.
- **Kerbs:** whether each side has one, on every length (1,625 km have one on either side). It has no line of its own:
  it stands at the road's edge as drawn.
- **No barriers:** the dataset has none, so the ground's slope still places them.

**Where it comes from.** A build never fetches it: `scripts/mirror_road_survey.py --state wa` downloads the file (53 MB)
into one SQLite file in longitude and latitude, which the worker reads by box (`wa_road_survey` in the settings,
`MAPCREATOR_WA_ROAD_SURVEY`).
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import shapely

from mapcreator.core.road_survey import Side, Stretch, Survey
from mapcreator.providers import road_survey as mirror
from mapcreator.providers.wa import main_roads

DATASET = "mrwa-pavement-and-surfacing-state"
PORTAL = main_roads.page(DATASET)
MIRROR_EPSG = 4326  # WA spans four MGA zones
LANE_M = (2.5, 4.5)  # a width outside this isn't one lane's
SHOULDER_MOST_M = 4.0  # a "shoulder" wider than this is something else (a stopping bay, a widening)
ATTRIBUTION = main_roads.attribution(
    "Pavement and Surfacing State", note="Used for lane widths, sealed shoulders and which sides have a kerb, beside the OpenStreetMap road and not merged with it.")


def _shoulder(p: dict, side: str) -> tuple[float, float] | None:
    if p.get(f"SHOULDER_SEALED_{side}") == "No":
        return 0.0, 0.0
    v = p.get(f"SEALED_SHOULDER_{side}")
    v = None if v is None else round(float(v), 2)
    return (v, v) if v is not None and 0.0 <= v <= SHOULDER_MOST_M else None


def _kerb(p: dict, side: str) -> bool | None:
    return {"Yes": True, "No": False}.get(p.get(f"KERB_{side}"))


def stretch(feature: dict) -> Stretch | None:
    """A length of road, its line in longitude and latitude the way its traffic goes where that's one way; None where
    it has no line, or nothing to say."""
    p, g = feature.get("properties") or {}, feature.get("geometry") or {}
    at = g.get("coordinates") or []
    if g.get("type") != "LineString" or len(at) < 2 or p.get("UNSEALED") == "Yes":
        return None
    line = shapely.LineString([q[:2] for q in at])
    if line.length <= 0:
        return None
    lanes, wide = p.get("NO_OF_LANES"), p.get("TRAFFICABLE_SURF_WIDTH")
    lane = round(float(wide) / int(lanes), 2) if lanes and wide else None
    if lane is not None and not LANE_M[0] <= lane <= LANE_M[1]:
        lane = None
    left, right = (Side(shoulder_m=_shoulder(p, k), kerb=_kerb(p, k)) for k in "LR")
    if p.get("CWY") == "Right":
        line, left, right = line.reverse(), right, left
    return Stretch(line, left, right, (lane, lane) if lane is not None else None,
                   one_way=p.get("CWY") in ("Left", "Right"))


def fetch(user_agent: str = "mapcreator mirror") -> tuple[list[Stretch], str | None]:
    """Every length of State road, and the dataset's date (ISO) or None."""
    modified, features = main_roads.download(DATASET, user_agent)
    return [st for st in map(stretch, features) if st is not None], modified


def write_mirror(path: str | Path, stretches: Iterable[Stretch], meta: dict) -> int:
    return mirror.write_mirror(path, stretches, {"url": PORTAL, "licence": main_roads.LICENCE} | meta, epsg=MIRROR_EPSG)


def read(path: str | Path, bbox: tuple[float, float, float, float], epsg: int, source: str = "") -> Survey:
    """The mirror's stretches meeting `bbox` (in `epsg`, the route's CRS), their lines in `epsg`."""
    return mirror.read(path, bbox, epsg, source)
