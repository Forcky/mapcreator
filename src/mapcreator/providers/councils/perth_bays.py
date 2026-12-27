"""The City of Perth's on-street parking, read from the kerb lines' mirror (`kerb_bays`).

**What the layer holds** ("Parking Bays Restrictions", ArcGIS Online, CC BY 4.0, credited "City of Perth", read 26 Dec
2026): layer 0 of `services7.arcgis.com/v8XBa2naYNQGOjlG/arcgis/rest/services/PS_AST_PARKINGBAYSEXPLODED_PV`, 8,677
outlines, 94% of them at a kerb, asked for in EPSG:28350. Each is one restriction of one bay: `RESTRICT_TYPE` ("MOTOR
VEHICLE PARKING", "CLEARWAY (AM & PM)", "ACROD PARKING"), `RESTRICT_DESC` (its words, with its limit and hours) and
`FEE`. A bay with a loading zone by day and free parking by night has two outlines, and `kerb_bays.main` picks one.

**Types** (`KINDS`): by the first words of `RESTRICT_TYPE`. ACROD is Western Australia's permit for people with a
disability. A pick-up and set-down bay is signed with its time limit. A bay for charter, work or authorised vehicles has no
sign of ours that fits, and isn't drawn.
"""

from __future__ import annotations

import re

import shapely

from mapcreator.providers.base import Attribution
from mapcreator.providers.councils import kerb_bays as kb
from mapcreator.providers.councils import kerb_lines as kl
from mapcreator.providers.councils.kerb_use import Restriction

PERTH_BAYS = "perth_bays"
EPSG = 28350
ATTRIBUTIONS = {
    PERTH_BAYS: Attribution(
        dataset='"Parking Bays Restrictions" from the City of Perth',
        holder="City of Perth",
        licence="CC BY 4.0",
        licence_url="https://creativecommons.org/licenses/by/4.0/",
    ),
}
BAYS = f"{kl.PERTH_SERVICES}/PS_AST_PARKINGBAYSEXPLODED_PV/FeatureServer/0"
PAGE = 1000
AREA = kl.AREAS[kl.PERTH]
PAID = "paid "  # put before a kind whose bays charge a fee
# What a restriction's type begins with -> (its `core.parking` type with a limit, and without).
KINDS = (
    ("paid motor vehicle", ("roameter", "roameter")), ("motor vehicle", ("roaptl", "parking")),
    ("electric motor vehicle", ("roaptl", "parking")), ("motorcycle", ("roamptl", "roamp")),
    ("pick up", ("roaptl", "parking")), ("pickup", ("roaptl", "parking")), ("clearway", ("roaclwy", "roaclwy")),
    ("loading zone", ("roaldzn", "roaldzn")), ("acrod", ("roadis", "roadis")), ("bus zone", ("roabuszon", "roabuszon")),
    ("blue cat bus", ("roabuszon", "roabuszon")), ("taxi zone", ("roataxi", "roataxi")),
    ("no standing", ("roanostd", "roanostd")), ("no parking", ("roanoprk", "roanoprk")),
)
UNMARKED = frozenset({"roaclwy", "roabuszon", "roataxi", "roanostd", "roanoprk"})
_LIMIT = re.compile(r"\b(\d+)\s*(hour|min)", re.I)
_RESIDENTS = re.compile(r"\bresident(?:s|ial)? permits? excepted\b", re.I)


def restriction(rid: int, bay: kb.Bay) -> Restriction | None:
    """A mirrored bay as a restriction, or None for a kind with none (module notes)."""
    name = bay.kind.removeprefix(PAID) if "motorcycle" in bay.kind else bay.kind
    kinds = next((k for words, k in KINDS if name.startswith(words)), None)
    if kinds is None and name.startswith(PAID):
        kinds = next((k for words, k in KINDS if name.removeprefix(PAID).startswith(words)), None)
    if kinds is None:
        return None
    kind = kinds[0] if bay.minutes else kinds[1]
    if kind == "roanostd" and _RESIDENTS.search(bay.words or ""):
        kind = "roaothp"  # a residents' bay
    when = kb.hold(bay.words)
    motorbikes = kind in ("roamp", "roamptl")
    return Restriction(rid, kind, str(bay.minutes) if bay.minutes else None, None if motorbikes else bay.spaces,
                       when.day_from, when.day_to, when.time_from, when.time_to, None, bay.line, yellow=False,
                       lined=kind not in UNMARKED, signed=kind != "parking", angle=None if motorbikes else bay.angle)


def limit(words: str | None) -> int | None:
    """A restriction's limit in minutes, from its words ("MOTOR VEHICLE 3HOUR NO FEE", "LOADING ZONE 30 MIN")."""
    m = _LIMIT.search(words or "")
    return int(m.group(1)) * (60 if m.group(2).lower() == "hour" else 1) if m else None


def rows(bays, kerbs: list) -> list[kb.Bay]:
    """The bays at a kerb: `bays` each (attributes, outline)."""
    out = []
    for a, outline in bays:
        kind = " ".join(str(a.get("RESTRICT_TYPE") or "").lower().split())
        words = " ".join(str(a.get("RESTRICT_DESC") or "").split()) or None
        if kind:
            out.append(((PAID if a.get("FEE") == "Y" else "") + kind, limit(words), words, outline))
    return kb.at_kerbs(out, kerbs)


def perth(bbox: tuple[float, float, float, float] | None = None, user_agent: str = "mapcreator mirror",
          kerbs: list | None = None) -> list[kb.Bay]:
    """The city's bays, all of them or those in `bbox` (MGA50). `kerbs`: its kerb lines, where they're already
    fetched."""
    if kerbs is None:
        box = None if bbox is None else (bbox[0] - 20.0, bbox[1] - 20.0, bbox[2] + 20.0, bbox[3] + 20.0)
        kerbs = kl.perth_lines(box, user_agent)
    bays = [(a, kl.polygon(g)) for a, g in kl.layer_rows(BAYS, "RESTRICT_TYPE,RESTRICT_DESC,FEE", "1=1", EPSG, PAGE, bbox,
                                                         user_agent, "Perth's parking bays")]
    return rows([(a, p) for a, p in bays if isinstance(p, shapely.Polygon)], [line for _, line in kerbs])


COUNCIL = kb.Council(PERTH_BAYS, EPSG, AREA, restriction, perth)
in_area, read, live = COUNCIL.in_area, COUNCIL.read, COUNCIL.live
