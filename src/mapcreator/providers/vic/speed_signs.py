"""Victoria's speed limit signs, one by one: the Department of Transport and Planning's "Speed Signs", read from a local
mirror.

**The dataset:** "Speed Signs" on Transport Victoria's open data portal (dataset `speed-signs`; "Creative Commons
Attribution 4.0", CKAN `CC-BY-4.0`), "the location of every Speed Limit sign across Victoria", a new GeoJSON of about
180 MB each month (107,955 signs in November 2026's). The portal adds that "there may be instances where signs are
not yet recorded", and makes no claim to its accuracy.

**What's read** (`sign_from`): signs that show one limit at all hours, `Standard Speed Limit` and `Speed Limit AREA`.
A school, shopping strip or other part-time sign is left out, as such zones are (`providers.vic.speed_zones`), so no
part-time limit becomes a permanent one; so are electronic signs, END AREA and shared zone signs, those that only
warn of a limit ahead, and signs marked as removed or not yet put up.
- `bearing` is the way the face points and `side_of_road` the reading driver's side. Neither is explained on the
  portal. They were checked on 3,500 signs round inner Melbourne and the Dandenongs against OpenStreetMap's roads (27
  Dec 2026): read this way, five in six of the signs marked `Left` over 3 m from the line are on the side they say.
  Half the points are within 3 to 5 m of the road's centreline.
- `sign_size` gives the board's size in millimetres.

**Where it comes from.** A build never fetches it. An operator job (`scripts/mirror_speed_signs.py`, outside the
worker) finds the newest month and writes one SQLite file, which the worker reads by box (`vic_speed_signs` in the
settings, `MAPCREATOR_VIC_SPEED_SIGNS`).
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator
from pathlib import Path

from mapcreator.core.posted_signs import AREA, SPEED, Sign
from mapcreator.providers import posted_signs as mirror
from mapcreator.providers.base import LONLAT_CRS, Attribution

SOURCE = "vic_speed_signs"
PORTAL = "https://opendata.transport.vic.gov.au/dataset/speed-signs"
PACKAGE = "https://opendata.transport.vic.gov.au/api/3/action/package_show?id=speed-signs"
MIRROR_EPSG = LONLAT_CRS  # Victoria spans two MGA zones
COMPLETE = True  # the dataset has "every Speed Limit sign across Victoria"
KINDS = {"standard speed limit": SPEED, "speed limit area": AREA}
SIDES = {"left": "left", "right": "right", "both": "both"}
_SIZE = re.compile(r"\((\d{3,4}) x (\d{3,4})\)")
ATTRIBUTION = Attribution(
    dataset='"Speed Signs" from the Department of Transport and Planning, via Transport Victoria\'s open data portal',
    holder="© State of Victoria (Department of Transport and Planning)",
    licence="CC BY 4.0",
    licence_url="https://creativecommons.org/licenses/by/4.0/",
    note="Signs stand on the road as built, at their recorded distance along it; part-time signs are left out.",
)


def sign_from(feature: dict) -> Sign | None:
    """A sign from one of the file's features, or None for one that isn't read (see the module's notes)."""
    p = feature.get("properties") or {}
    at = (feature.get("geometry") or {}).get("coordinates") or ()
    kind = KINDS.get(str(p.get("sign_type") or "").strip().lower())
    if kind is None or len(at) < 2 or None in at[:2] or p.get("date_sign_removed"):
        return None
    if any(p.get(k) for k in ("variable_time_1_from", "variable_time_1_days", "variable_calendar_type")):
        return None
    if "pending" in str(p.get("speed_sign_change_request_status") or "").lower():
        return None
    value = _number(p.get("speed"))
    if value is None or not 5 <= value <= 130:
        return None
    faces, size = _number(p.get("bearing")), _SIZE.search(str(p.get("sign_size") or ""))
    return Sign(id=str(p["speed_sign_id"]), xy=(float(at[0]), float(at[1])), kind=kind, value=int(value),
                faces=None if faces is None else faces % 360.0,
                side=SIDES.get(str(p.get("side_of_road") or "").strip().lower()),
                board=(int(size[1]) / 1000.0, int(size[2]) / 1000.0) if size else None)


def _number(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def read(path: str | Path, bbox: tuple[float, float, float, float], epsg: int, source: str = "") -> list[Sign]:
    """The mirror's signs in `bbox` (in `epsg`, the route's CRS)."""
    return mirror.read(path, bbox, epsg, source)


# -- the operator's job ------------------------------------------------------------------------------------------------

def signs(lines: Iterable[str]) -> Iterator[Sign]:
    """The signs in the file's lines: it's written a feature to a line, so it's never held whole. A file that isn't, or
    is cut short, raises."""
    seen = closed = False
    for text in lines:
        text = text.strip().rstrip(",")
        closed = text == "}" or (closed and not text)
        if text.startswith("{") and '"Feature"' in text[:40]:
            seen = True
            found = sign_from(json.loads(text))
            if found is not None:
                yield found
    if not seen or not closed:
        raise ValueError("the speed signs' file isn't complete, or isn't a feature to a line any more")


def newest(package: dict) -> dict:
    """The newest GeoJSON among the dataset's files (CKAN's `package_show`)."""
    files = [r for r in package["result"]["resources"] if str(r.get("format") or "").lower() == "geojson"]
    return max(files, key=lambda r: str(r.get("last_modified") or r.get("created") or ""))


def fetch_to(path: str | Path, fetched: str, user_agent: str = "mapcreator mirror") -> tuple[int, str]:
    """Write the mirror from the newest month's file. Returns how many signs, and the file's name."""
    import httpx

    with httpx.Client(timeout=120.0, headers={"User-Agent": user_agent}, follow_redirects=True) as client:
        got = client.get(PACKAGE)
        got.raise_for_status()
        file = newest(got.json())
        with client.stream("GET", file["url"]) as r:
            r.raise_for_status()
            n = mirror.write_mirror(path, signs(r.iter_lines()), {
                "url": PORTAL, "licence": ATTRIBUTION.licence, "fetched": fetched,
                "modified": file.get("last_modified")}, epsg=MIRROR_EPSG, source=SOURCE)
    return n, str(file.get("name"))
