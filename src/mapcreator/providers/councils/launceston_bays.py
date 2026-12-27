"""The City of Launceston's on-street parking, read from the kerb lines' mirror (`kerb_bays`).

**What the layers hold** ("Parking", ArcGIS Online, CC BY 4.0, credited "City of Launceston", read 26 Dec 2026):
layers 2 and 4 of `services.arcgis.com/yeXpdyjk3azbqItW/arcgis/rest/services/Parking/FeatureServer`, in EPSG:28355.
- `Parking_Bays`: 4,721 outlines, 89% of them at a kerb (the rest are car parks'). `Class` is the kind of bay
  (`KINDS`), `Parktime_mins` its limit and `Signinfo` its sign's words, which half have. `Mode` says which aren't in use.
- `Yellow_Lines`: 1,603 lines, a median 0.4 m out from the kerb, whose `Mode` says which are only proposed or planned:
  the active ones coded "yellow line" are taken.

The bays were surveyed from 2008 on, so a sign changed since may differ. A bay with no limit in the data is drawn
without a sign, as is an unrestricted one. The layer of signs isn't used: `core.parking` stands them where a zone
starts and ends.
"""

from __future__ import annotations

import shapely

from mapcreator.providers.base import Attribution
from mapcreator.providers.councils import kerb_bays as kb
from mapcreator.providers.councils import kerb_lines as kl
from mapcreator.providers.councils.kerb_use import Restriction

LAUNCESTON_BAYS = "launceston_bays"
EPSG = 28355
ATTRIBUTIONS = {
    LAUNCESTON_BAYS: Attribution(
        dataset='"Parking" (bays and yellow lines) from the City of Launceston',
        holder="City of Launceston",
        licence="CC BY 4.0",
        licence_url="https://creativecommons.org/licenses/by/4.0/",
    ),
}
SERVICE = "https://services.arcgis.com/yeXpdyjk3azbqItW/arcgis/rest/services/Parking/FeatureServer"
BAYS, YELLOW_LINES = f"{SERVICE}/2", f"{SERVICE}/4"
PAGE = 1000
YELLOW = "yellow line"
AREA = kl.AREAS[kl.LAUNCESTON]
# A bay's `Class` -> (its `core.parking` type with a limit, and without).
KINDS = {
    "unrestricted": ("roaptl", "parking"), "signed": ("roaptl", "parking"), "restricted": ("roaptl", "parking"),
    "multibay metered": ("roameter", "roameter"), "metered": ("roameter", "roameter"),
    "permit": ("roaresp", "roaothp"), "motorbike": ("roamptl", "roamp"), "accessible": ("roadis", "roadis"),
    "bus stop": ("roabuszon", "roabuszon"), "loading zone": ("roaldzn", "roaldzn"),
    "no parking": ("roanoprk", "roanoprk"), "no standing": ("roanostd", "roanostd"),
    "clearway": ("roaclwy", "roaclwy"), "taxi zone": ("roataxi", "roataxi"), "taxi": ("roataxi", "roataxi"),
}
# Kinds with bay marks; the others' kerb is kept clear.
MARKED = frozenset({"roaptl", "parking", "roameter", "roaresp", "roaothp", "roamptl", "roamp", "roadis", "roaldzn"})


def restriction(rid: int, bay: kb.Bay) -> Restriction | None:
    """A mirrored bay or yellow line as a restriction, or None for a kind that isn't one (a parklet)."""
    if bay.kind == YELLOW:
        return Restriction(rid, "roanostd", None, None, None, None, None, None, "Yellow line", bay.line, yellow=True,
                           lined=False, signed=False)
    kinds = KINDS.get(bay.kind)
    if kinds is None:
        return None
    kind = kinds[0] if bay.minutes else kinds[1]
    when = kb.hold(bay.words)
    motorbikes = kind in ("roamp", "roamptl")  # a car bay's lines would reach the lane (`parking_lines`)
    return Restriction(rid, kind, str(bay.minutes) if bay.minutes else None, None if motorbikes else bay.spaces,
                       when.day_from, when.day_to, when.time_from, when.time_to, None, bay.line, yellow=False,
                       lined=kind in MARKED, signed=kind != "parking", angle=None if motorbikes else bay.angle)


def _minutes(v) -> int | None:
    try:
        n = int(v)
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


def rows(bays, yellow, kerbs: list) -> list[kb.Bay]:
    """The bays at a kerb and the yellow lines: `bays` each (attributes, outline), `yellow` each (attributes, line)."""
    def text(a, name):
        return " ".join(str(a.get(name) or "").split())

    outlines = [(text(a, "Class").lower(), _minutes(a.get("Parktime_mins")), text(a, "Signinfo") or None, outline)
                for a, outline in bays if text(a, "Mode").lower() != "inactive" and text(a, "Class")]
    lines = [kb.Bay(YELLOW, None, None, 0, None, line) for a, line in yellow
             if text(a, "Mode").lower() == "active" and text(a, "Code").lower() == YELLOW and line.length > 0]
    return kb.at_kerbs(outlines, kerbs) + lines


def launceston(bbox: tuple[float, float, float, float] | None = None, user_agent: str = "mapcreator mirror",
               kerbs: list | None = None) -> list[kb.Bay]:
    """The council's bays and yellow lines, all of them or those in `bbox` (MGA55). `kerbs`: its kerb lines, where
    they're already fetched."""
    if kerbs is None:
        kerbs = kl.launceston_lines(_wider(bbox), user_agent)
    bays = [(a, kl.polygon(g)) for a, g in kl.layer_rows(BAYS, "Class,Parktime_mins,Signinfo,Mode", "1=1", EPSG, PAGE,
                                                         bbox, user_agent, "Launceston's parking bays")]
    yellow = list(kl.layer_features(YELLOW_LINES, "Mode,Code", "1=1", EPSG, PAGE, bbox, user_agent,
                                    "Launceston's yellow lines"))
    return rows([(a, p) for a, p in bays if isinstance(p, shapely.Polygon)], yellow, [line for _, line in kerbs])


def _wider(bbox):
    return None if bbox is None else (bbox[0] - 20.0, bbox[1] - 20.0, bbox[2] + 20.0, bbox[3] + 20.0)


COUNCIL = kb.Council(LAUNCESTON_BAYS, EPSG, AREA, restriction, launceston)
in_area, read, live = COUNCIL.in_area, COUNCIL.read, COUNCIL.live
