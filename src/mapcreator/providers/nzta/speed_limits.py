"""New Zealand's speed limits: the National Speed Limit Register, kept by the NZ Transport Agency Waka Kotahi (NZTA).

The register is the law's own record: a limit holds because it's in it. NZTA publishes it every night on its open data
site as areas, each round the road or the town it holds for, under CC BY 4.0 (the item's own licence, read 27 Dec 2026).
It keeps the limits of the past and those to come, and those that hold for some hours or months only, so `areas` takes
the permanent ones in force today. They come from a local file (`providers.nz_records`), which has
those to come as well, so a new limit starts on its day.

Each evening's publication empties the register and fills it again over some hours (29 December 2026's from 05:00 to 07:27
UTC), and some stop short: that one with 70,071 areas of 92,433, and the evening before's without the open road's 100
km/h in 50 of 67 districts. A limit missing from such a night isn't only a road without one, since a town's 50 may be
gone from inside its district's 100. So the local file is only made from a whole register that nobody is filling
(`LAYER.least`, `nz_records.SETTLED`). A road it says nothing about has OpenStreetMap's limit.
"""

from __future__ import annotations

import time

from mapcreator.config import Settings
from mapcreator.providers import nz_records
from mapcreator.providers.base import Attribution
from mapcreator.providers.speed_zones import Area, SpeedZones
from mapcreator.providers.tas_list.tasveg import esri_polygon

ATTRIBUTION = Attribution(dataset="National Speed Limit Register", holder="NZ Transport Agency Waka Kotahi",
                          licence="CC BY 4.0", licence_url="https://creativecommons.org/licenses/by/4.0/")
URL = "https://services.arcgis.com/CXBb7LAjgIIdcsPt/ArcGIS/rest/services/SpeedLimitZoneFull__View/FeatureServer/0"
FIELDS = ("OBJECTID,rcaZoneReferenceName,speedLimitZoneValue,speedLimitZoneName,speedLimitZoneStartDate,"
          "speedLimitZoneEndDate,whenEffective,whenIneffective")
# An old limit's area can be a whole district's, so those that have ended aren't asked for.
WHERE = ("speedCategoryName = 'Permanent' AND (speedLimitZoneEndDate IS NULL OR speedLimitZoneEndDate > "
         "CURRENT_TIMESTAMP) AND (whenIneffective IS NULL OR whenIneffective > CURRENT_TIMESTAMP)")
LAYER = nz_records.Layer("speed_limits", URL, FIELDS, cache="nz_speed_limits", where=WHERE, page=200, decimals=1,
                         least=92_000)  # 92,433 on 27 Dec 2026; it keeps the old limits, so it only grows
KMH = range(10, 121, 10)


def in_force(attributes: dict, now_ms: float) -> bool:
    """Whether a limit holds at a time (milliseconds, as the register's own dates)."""
    begins = [attributes.get(k) for k in ("speedLimitZoneStartDate", "whenEffective")]
    ends = [attributes.get(k) for k in ("speedLimitZoneEndDate", "whenIneffective")]
    return all(t is None or t <= now_ms for t in begins) and all(t is None or t > now_ms for t in ends)


def from_features(features: list[dict], now_ms: float) -> SpeedZones:
    out, seen = [], set()
    for f in features:
        a = f.get("attributes") or {}
        limit = str(a.get("speedLimitZoneValue") or "").strip()
        if a.get("OBJECTID") in seen or not limit.isdigit() or int(limit) not in KMH or not in_force(a, now_ms):
            continue
        shape = esri_polygon((f.get("geometry") or {}).get("rings") or [])
        if shape.is_empty:
            continue
        seen.add(a.get("OBJECTID"))
        name = " ".join(str(a.get("speedLimitZoneName") or a.get("rcaZoneReferenceName") or "").split())
        out.append(Area(int(a["OBJECTID"]), name, int(limit), shape))
    return SpeedZones(out)


def areas(boxes: list[tuple], epsg: int, settings: Settings, now_ms: float | None = None) -> SpeedZones:
    """The limits in force today in the boxes (in `epsg`), each once."""
    now_ms = time.time() * 1000 if now_ms is None else now_ms
    out = SpeedZones()
    for box in boxes:
        out = out.merged(from_features(nz_records.ask(LAYER, box, epsg, settings), now_ms))
    return out
