"""South Australia's road signs, one by one: the Department for Infrastructure and Transport's "Road Signs", read from a
local mirror.

**The dataset** (Data.SA's `regulatory-signs-on-state-maintained-roads`; CC BY 4.0 on its record, CC BY 3.0 AU in the
file's own `License.txt`, both read 27 Dec 2026): 138,885 signs of every type beside the roads the State maintains, a
point each in GDA2020, with a design code (AS 1742's, with a letter for its size: `R4-1B`) and a message. The regulatory
and warning ones are kept (`signs_from`), and the guide signs with the towns ahead (`core.distance_signs`) or a town's or a creek's name (`core.town_names`), 550 and
515 of them. Signs at one point share a post.

**The way a sign faces isn't recorded,** so `faces` is None and `core.posted_signs` takes it from the side of the road. On
2,213 curve and turn signs more than 2 m off OpenStreetMap's line, whose road bends within 250 m, that points 96% the way
of the bend (27 Dec 2026).

**What's put right here:**
- A sign the record says is missing ("MISSING CURVE LEFT") isn't there, so it's left out.
- Where the code has no side and the message does ("SIDE ROAD LEFT"), the code gets it (`_sided`).
- SA's own codes for designs known by another are read as that one (`SAME_AS`).

- A rule on a post with a time plate or a school zone's holds only at some hours, and the build doesn't draw the hours,
  so it's left out.

**Speed signs:** the value is the number in the message (`value_of`). Where there's none, the zone's limit is taken when
the sign is drawn. Left out: the ends of limits, electronic and folding signs, and those that apply while another is blank.

**It's not every sign:** council roads' aren't in it, so both `COMPLETE` flags are off.

**Where it comes from.** A build never fetches it. An operator job (`scripts/mirror_road_signs.py --state sa`, outside the
worker) downloads the zip (11 MB) into one SQLite file, which the worker reads by box (`sa_road_signs` in the settings,
`MAPCREATOR_SA_ROAD_SIGNS`).
"""

from __future__ import annotations

import io
import json
import re
import zipfile
from collections import defaultdict
from collections.abc import Iterable, Iterator
from email.utils import parsedate_to_datetime
from pathlib import Path

from mapcreator.core import distance_signs, town_names
from mapcreator.core.posted_signs import AREA, SPEED, Sign, plain_code
from mapcreator.providers import posted_signs as mirror
from mapcreator.providers.base import LONLAT_CRS, Attribution

SOURCE = "sa_road_signs"
PORTAL = "https://data.sa.gov.au/data/dataset/regulatory-signs-on-state-maintained-roads"
ZIP = "https://www.dptiapps.com.au/dataportal/RoadSigns_geojson.zip"
MEMBER = "RoadSigns_GDA2020.geojson"
MAX_UNZIPPED = 300_000_000  # bytes: it's 35 MB
MIRROR_EPSG = LONLAT_CRS
COMPLETE = COMPLETE_RULES = False  # State maintained roads only
LICENCE = "CC BY 4.0"
ATTRIBUTION = Attribution(
    dataset='"Regulatory Signs on State Maintained Roads"',
    holder="© Government of South Australia (Department for Infrastructure and Transport)",
    licence=LICENCE,
    licence_url="https://creativecommons.org/licenses/by/4.0/",
    note="Signs stand on the road as built, at their recorded distance along it; which way each faces is worked out "
         "from its side of the road.",
)
TYPES = ("Regulatory", "Warning")
NAMED = town_names.KINDS  # and of the guide signs, those with a town's or a creek's name
SPEED_CODES = {"R4-1": SPEED, "R4-10": AREA}
PART_TIME = ("R9-1", "R4-8", "R4-9", "R3-SA", "R4-SA")  # time plates and school zones, by how the code begins
_NOT_ALWAYS = re.compile(r"\bEND\b|BLANK|ELECTRONIC|VMS|FOLDING|SLOW DOWN|CHILDREN|SCHOOL", re.IGNORECASE)
SAME_AS = {"W5-7-1": "W5-7", "W1-5(L)": "W1-5", "W1-5(R)": "W1-5", "W6-1(L)": "W6-1", "W6-1(R)": "W6-1",
           "W6-3(L)": "W6-3", "W6-3(R)": "W6-3"}
SIDED = frozenset({"R2-6", "R2-9", "R2-14", "W1-1", "W1-2", "W1-3", "W1-4", "W1-7", "W2-4", "W2-8", "W2-9", "W8-3"})
_SIDE = re.compile(r"\b(LEFT|RIGHT)\b|\( ?([LR]) ?\)", re.IGNORECASE)
_NUMBER = re.compile(r"(?<!\d)(\d{2,3})(?!\d)")


def value_of(message) -> int | None:
    """The limit a speed sign's message gives ("60", "80 KM/H", "Speed Restriction (40)"), or None."""
    found = {int(v) for v in _NUMBER.findall(str(message or ""))}
    found = {v for v in found if v % 10 == 0 and 10 <= v <= 110}
    return found.pop() if len(found) == 1 else None


def _sided(code: str, message: str) -> str:
    """A design that comes in two hands, with the hand its message names where the code has none."""
    if code not in SIDED:
        return SAME_AS.get(code, code)
    hands = {(word or letter)[0].upper() for word, letter in _SIDE.findall(message)}
    return f"{code}({hands.pop()})" if len(hands) == 1 else code


def signs_from(features: Iterable[dict]) -> Iterator[Sign]:
    """The records of the regulatory and warning signs, in the file's order."""
    posts = defaultdict(list)
    for f in features:
        p, at = f.get("properties") or {}, (f.get("geometry") or {}).get("coordinates") or ()
        if len(at) >= 2 and None not in at[:2]:
            posts[f"{at[0]:.7f},{at[1]:.7f}"].append((p, (float(at[0]), float(at[1]))))
    for post, members in posts.items():
        some_hours = any(str(p.get("signcode") or "").strip().upper().startswith(PART_TIME) for p, _ in members)
        for p, at in members:
            text = " ".join(str(p.get("message") or "").split())
            code = plain_code(p.get("signcode"))
            if code == distance_signs.KIND:
                text = distance_signs.listed(text)
                if text is None:
                    continue
            elif code in NAMED:  # some records say only what kind of sign it is
                if town_names.name_on(text) is None:
                    continue
            elif p.get("signtype") not in TYPES or not code or "MISSING" in text.upper():
                continue
            kind, value = SPEED_CODES.get(code), None
            if some_hours and code.startswith("R") and not code.startswith("R1"):
                continue  # a limit, a banned turn or a lane rule that the time plate under it bounds
            if kind is None:
                kind = _sided(code, text)
            elif _NOT_ALWAYS.search(text):
                continue
            else:
                value = value_of(text)
            yield Sign(id=str(p.get("deptassetid") or p.get("uid")), xy=at, kind=kind, value=value, post=post,
                       text=text or None)


def read(path: str | Path, bbox: tuple[float, float, float, float], epsg: int, source: str = "") -> list[Sign]:
    """The mirror's signs in `bbox` (in `epsg`, the route's CRS)."""
    return mirror.read(path, bbox, epsg, source)


# -- the operator's job ------------------------------------------------------------------------------------------------

def features_in(blob: bytes) -> list[dict]:
    """The GDA2020 GeoJSON's features, from the zip."""
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        info = next((i for i in z.infolist() if Path(i.filename).name == MEMBER), None)
        if info is None:
            raise ValueError(f"South Australia's road signs: no {MEMBER} in the zip")
        if info.file_size > MAX_UNZIPPED:
            raise ValueError(f"South Australia's road signs: {MEMBER} is {info.file_size} bytes, over {MAX_UNZIPPED}")
        return json.loads(z.read(info))["features"]


def fetch_to(path: str | Path, fetched: str, user_agent: str = "mapcreator mirror") -> tuple[int, str | None]:
    """Write the mirror from the State's zip. Returns how many signs, and the file's date (ISO)."""
    from mapcreator.providers.councils.kerb_lines import _get

    r = _get(ZIP, timeout=300.0, user_agent=user_agent)
    stamp = r.headers.get("last-modified")
    modified = parsedate_to_datetime(stamp).date().isoformat() if stamp else None
    n = mirror.write_mirror(path, signs_from(features_in(r.content)), {
        "url": PORTAL, "licence": LICENCE, "fetched": fetched, "modified": modified}, epsg=MIRROR_EPSG, source=SOURCE)
    return n, modified
