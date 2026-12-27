"""Councils' street lights, at their own places: the City of Launceston's, the City of Perth's and the City of Moreton
Bay's, for `core.street_lights`, read from the kerb lines' mirror.

- **City of Launceston Light_Poles** (ArcGIS Online, item "RoadAssets", CC BY 4.0, credited "City of Launceston", read
  26 Dec 2026): layer 2 of `services.arcgis.com/yeXpdyjk3azbqItW/arcgis/rest/services/RoadAssets/FeatureServer`, 1,642
  poles in EPSG:28355, a median 2.3 m from a kerb. Most were digitised in 2013, the rest since 2018. It covers the
  middle of the city, not every suburb.
- **City of Perth Street Lights** (ArcGIS Online, CC BY 4.0, credited "City of Perth", read 26 Dec 2026): layer 0 of
  `services7.arcgis.com/v8XBa2naYNQGOjlG/arcgis/rest/services/INF_PWR_LIGHTING_TVW_PV`, 4,304 of every kind, asked for in
  EPSG:28350. `LIGHT_CATEGORY` (cut to ten letters in the data) says which stand on a pole of their own (`PERTH_POLES`,
  2,459 of them); bollards, uplights, lights on walls or wires, floodlights and switchboards aren't taken, nor are the
  343 "Anodised A", as what they are isn't said.

- **City of Moreton Bay "CMB Council Assets"** (ArcGIS Online, "Creative Commons Attribution 4.0 International License",
  the `licenseInfo` of the item in the council's own account, credited "City of Moreton Bay", read 27 Dec 2026): layer 1,
  Electrical Fitting, of `services-ap1.arcgis.com/152ojN3Ts9H3cdtl/arcgis/rest/services/CMB_Council_Assets/FeatureServer`,
  55,168 points in EPSG:7856, updated daily. 45,051 are taken: the lights along its streets, the power company's as well
  as its own. Pits, switchboards, cameras and the lights of car parks, sports grounds and playgrounds aren't
  (`MORETON_BAY_DESCRS`, `MORETON_BAY_ELSEWHERE`).
  - `HEIGHT_M` is given for 95% of those beside a road, mostly 4 to 10 m; UNKNOWN_HEIGHT_M, their median, stands in for
    the rest. **The arm isn't given.** It's estimated from the pole (`moreton_bay_arm_m`): a steel or aluminium one of up
    to METAL_POST_TOP_M is the estates' kind with its lantern on top, any other has the arm of `core.street_lights`' rule
    for its height.
  - Nearly half are on the power company's timber poles (`MATERIALDESCRIPTION`), and hang from the power pole drawn there,
    if any (`core.street_lights`).
  - They're moved to where OSM's roads land (`to_road_frame`). As built, OSM's roads here stand 1.1 m south-south-west of
    the middle between the poles either side of them (0.46 m west and 0.97 m south, on 17,067 poles beside residential
    streets), most of the 1.5 m between GDA94 and GDA2020: the roads were drawn over GDA94 imagery and are read as
    GDA2020 (`providers.base.LONLAT_CRS`), as in Canberra (`providers.act.assets`). Moved with them, 0.4 m is left.

Launceston and Perth don't say how high a light is or how far its arm reaches: those are NaN here, and `core.street_lights.with_columns`
gives such a column its road's usual ones. A pole-top light has no arm, and is POST_TOP_M high (an estimate).

**Hobart's "Street_Lighting" isn't used**: its item says CC BY, but a field says its places came from Google Maps.

Not fetched by a build: the kerb lines' mirror job (`scripts/mirror_kerb_lines.py`) writes them into the councils'
SQLite file (`kerb_lines` in the settings): table `street_lights` (id, source, x, y, height and arm in metres or NULL, in
the source's CRS, and `timber`, 1 for one on a timber pole) with an R*Tree. A mirror from before they were added has none,
and the spacing rule lights the road; one of format 1 has no `timber` and none of Moreton Bay's, and is read as it is.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

import numpy as np

from mapcreator.core.street_lights import LOCAL, MAIN, MAIN_HEIGHT_M
from mapcreator.providers.base import LONLAT_CRS, Attribution
from mapcreator.providers.councils import kerb_lines as kl

FORMAT_VERSION = 2
READS = (1, 2)  # 1: before `timber`
LAUNCESTON_LIGHTS = "launceston_lights"
PERTH_LIGHTS = "perth_lights"
MORETON_BAY_LIGHTS = "moreton_bay_lights"
ATTRIBUTIONS = {
    LAUNCESTON_LIGHTS: Attribution(
        dataset='"RoadAssets" (light poles) from the City of Launceston',
        holder="City of Launceston",
        licence="CC BY 4.0",
        licence_url="https://creativecommons.org/licenses/by/4.0/",
    ),
    PERTH_LIGHTS: Attribution(
        dataset='"Street Lights" from the City of Perth',
        holder="City of Perth",
        licence="CC BY 4.0",
        licence_url="https://creativecommons.org/licenses/by/4.0/",
    ),
    MORETON_BAY_LIGHTS: Attribution(
        dataset='"CMB Council Assets" (Electrical Fitting) from the City of Moreton Bay',
        holder="City of Moreton Bay",
        licence="CC BY 4.0",
        licence_url="https://creativecommons.org/licenses/by/4.0/",
        note="Street lights beside the road only; their arms are estimated.",
    ),
}
# Each source's extent (26 Dec 2026) and 200 m more, (EPSG, box) in that CRS. One source a CRS.
AREAS = {
    LAUNCESTON_LIGHTS: (28355, (500100.0, 5406300.0, 525400.0, 5433800.0)),
    PERTH_LIGHTS: (28350, kl.AREAS[kl.PERTH]),
    MORETON_BAY_LIGHTS: (28356, (472000.0, 6968000.0, 521000.0, 7031000.0)),
}
LAUNCESTON_LAYER = f"{kl.LAUNCESTON_ASSETS}/2"
PERTH_LAYER = f"{kl.PERTH_SERVICES}/INF_PWR_LIGHTING_TVW_PV/FeatureServer/0"
PAGE = 1000
POST_TOP_M = 5.0
UNKNOWN = (math.nan, math.nan)
# `LIGHT_CATEGORY`, as far as the data has it -> (height, arm).
PERTH_POLES = {"Multi-func": UNKNOWN, "Pole singl": UNKNOWN, "Pole doubl": UNKNOWN, "Pole Quad": UNKNOWN,
               "Pole top m": (POST_TOP_M, 0.0), "Heritage l": (POST_TOP_M, 0.0)}

MORETON_BAY_LAYER = ("https://services-ap1.arcgis.com/152ojN3Ts9H3cdtl/arcgis/rest/services/CMB_Council_Assets/"
                     "FeatureServer/1")
MORETON_BAY_EPSG = 7856  # GDA2020 / MGA zone 56, the layer's own
MORETON_BAY_DESCRS = ("Light Pole", "Light", "Lighting Pole")
MORETON_BAY_ELSEWHERE = frozenset({"Carpark Lighting", "Floodlighting", "Space Lighting", "Playground Lighting",
                                   "Showground Lighting"})  # SUBTYPEDESCRIPTION: what stands beside a road by chance
METAL = ("steel", "aluminium")
METAL_POST_TOP_M = 5.5
LEAST_HEIGHT_M = 3.0  # lower is a bollard, or a height nobody filled in
UNKNOWN_HEIGHT_M = 7.0
_GDA94 = 4283


def source_for(bbox: tuple[float, float, float, float], epsg: int) -> str | None:
    """The source whose area a box (in `epsg`) reaches into, if any."""
    x0, y0, x1, y1 = bbox
    return next((k for k, (e, (a, b, c, d)) in AREAS.items()
                 if e == epsg and x0 <= c and x1 >= a and y0 <= d and y1 >= b), None)


# -- reading the mirror ------------------------------------------------------------------------------------------------

def read(path: str | Path, bbox: tuple[float, float, float, float], epsg: int) -> np.ndarray | None:
    """The mirror's lights in `bbox` (in `epsg`), a row each: x, y, height, arm (NaN where not known), and 1 for one on
    a timber pole; None where the mirror has none (written before they were added). The file is opened read-only and immutable."""
    source = source_for(bbox, epsg)
    uri = f"file:{Path(path).as_posix()}?mode=ro&immutable=1"
    con = sqlite3.connect(uri, uri=True)
    try:
        version = con.execute("SELECT value FROM meta WHERE key = 'street_lights_format_version'").fetchone()
        if version is None:
            return None
        if int(version[0]) not in READS:
            raise ValueError(f"street lights in {path}: format {version[0]} isn't {FORMAT_VERSION}; mirror again")
        timber = "t.timber" if int(version[0]) >= 2 else "0"
        rows = con.execute(
            f"SELECT t.x, t.y, t.height, t.arm, {timber} FROM street_lights_rtree r JOIN street_lights t ON t.id = r.id "
            "WHERE t.source = ? AND r.maxx >= ? AND r.minx <= ? AND r.maxy >= ? AND r.miny <= ? ORDER BY t.id",
            (source, bbox[0], bbox[2], bbox[1], bbox[3])).fetchall()
    finally:
        con.close()
    return np.array(rows, dtype=float).reshape(-1, 5)  # NULL becomes NaN


# -- writing (the mirror job) ------------------------------------------------------------------------------------------

def write_tables(con: sqlite3.Connection, lights: dict[str, list], meta: dict[str, dict]) -> None:
    """Add the lights' tables to a mirror being written (`kerb_lines.write_mirror`): `lights` is each source's list of
    (x, y, height, arm), with a fifth, 1, for one on a timber pole where that's known; `meta` its url, licence and dates."""
    con.executescript("""
        CREATE TABLE street_lights (id INTEGER PRIMARY KEY, source TEXT, x REAL, y REAL, height REAL, arm REAL,
                                    timber INTEGER);
        CREATE VIRTUAL TABLE street_lights_rtree USING rtree(id, minx, maxx, miny, maxy);
    """)
    con.execute("INSERT INTO meta VALUES ('street_lights_format_version', ?)", (str(FORMAT_VERSION),))
    k = 0
    for name, rows in lights.items():
        m = meta.get(name, {})
        con.execute("INSERT INTO sources VALUES (?, ?, ?, ?, ?, ?)",
                    (name, m.get("url"), m.get("licence"), m.get("fetched"), m.get("modified"), len(rows)))
        for x, y, height, arm, *timber in rows:
            k += 1
            con.execute("INSERT INTO street_lights VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (k, name, x, y, *(None if math.isnan(v) else v for v in (height, arm)), int(any(timber))))
            con.execute("INSERT INTO street_lights_rtree VALUES (?, ?, ?, ?, ?)", (k, x, x, y, y))


# -- fetching (the mirror job, and development) ------------------------------------------------------------------------

def rows(features, poles: dict | None = None) -> list[tuple]:
    """(x, y, height, arm) of each light, (attributes, Esri JSON point) each; with `poles`, only those of its
    categories."""
    out = []
    for a, g in features:
        size = UNKNOWN if poles is None else poles.get(str(a.get("LIGHT_CATEGORY") or "").strip())
        if size is not None and isinstance(g.get("x"), (int, float)) and isinstance(g.get("y"), (int, float)):
            out.append((float(g["x"]), float(g["y"]), *size))
    return out


def launceston_lights(bbox: tuple[float, float, float, float] | None = None, user_agent: str = "mapcreator mirror"):
    """Launceston's light poles, all of them or those in `bbox` (MGA55)."""
    return rows(kl.layer_rows(LAUNCESTON_LAYER, "OBJECTID", "1=1", AREAS[LAUNCESTON_LIGHTS][0], PAGE, bbox, user_agent,
                              "Launceston's light poles"))


def perth_lights(bbox: tuple[float, float, float, float] | None = None, user_agent: str = "mapcreator mirror"):
    """The City of Perth's lights on poles of their own, all of them or those in `bbox` (MGA50)."""
    return rows(kl.layer_rows(PERTH_LAYER, "LIGHT_CATEGORY", "1=1", AREAS[PERTH_LIGHTS][0], PAGE, bbox, user_agent,
                              "Perth's street lights"), PERTH_POLES)


@lru_cache(maxsize=1)
def _transformers():
    from pyproj import Transformer

    return (Transformer.from_crs(MORETON_BAY_EPSG, _GDA94, always_xy=True),
            Transformer.from_crs(LONLAT_CRS, AREAS[MORETON_BAY_LIGHTS][0], always_xy=True))


def to_road_frame(xy) -> np.ndarray:
    """Moreton Bay's coordinates (MORETON_BAY_EPSG) in the source's CRS (AREAS), moved as OSM's are (module notes)."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    gda94, osm = _transformers()
    return np.column_stack(osm.transform(*gda94.transform(xy[:, 0], xy[:, 1])))


def moreton_bay_arm_m(height: float, material: str) -> float:
    """How far a pole's lantern reaches over the road, estimated (module notes)."""
    if height <= METAL_POST_TOP_M and any(m in material.lower() for m in METAL):
        return 0.0
    return MAIN.arm_m if height >= MAIN_HEIGHT_M else LOCAL.arm_m


def moreton_bay_rows(features: Iterable[tuple[dict, dict]]) -> list[tuple]:
    """The street lights among Moreton Bay's features, (attributes, Esri JSON point) each: (x, y, height, arm), then 1
    for one on a timber pole."""
    out = []
    for a, g in features:
        if not all(isinstance(g.get(k), (int, float)) for k in "xy"):
            continue
        if a.get("SHORT_DESCR") not in MORETON_BAY_DESCRS or a.get("SUBTYPEDESCRIPTION") in MORETON_BAY_ELSEWHERE:
            continue
        height = float(a.get("HEIGHT_M") or 0.0)
        height = height if height >= LEAST_HEIGHT_M else UNKNOWN_HEIGHT_M
        material = str(a.get("MATERIALDESCRIPTION") or "")
        out.append((g["x"], g["y"], height, moreton_bay_arm_m(height, material), int("wood" in material.lower())))
    xy = to_road_frame([r[:2] for r in out]) if out else ()
    return [(float(x), float(y), *r[2:]) for r, (x, y) in zip(out, xy)]


def moreton_bay_lights(bbox: tuple[float, float, float, float] | None = None, user_agent: str = "mapcreator mirror"):
    """Moreton Bay's street lights, all of them or those in `bbox` (MGA56)."""
    names = ",".join(f"'{n}'" for n in MORETON_BAY_DESCRS)
    if bbox is not None:  # asked for in the layer's own CRS, less than 2 m from the box's
        bbox = (bbox[0] - 2.0, bbox[1] - 2.0, bbox[2] + 2.0, bbox[3] + 2.0)
    return moreton_bay_rows(kl.layer_rows(
        MORETON_BAY_LAYER, "OBJECTID,SHORT_DESCR,SUBTYPEDESCRIPTION,HEIGHT_M,MATERIALDESCRIPTION",
        f"SHORT_DESCR IN ({names})", MORETON_BAY_EPSG, 2 * PAGE, bbox, user_agent, "Moreton Bay's street lights"))


def live(bbox: tuple[float, float, float, float], cache_dir: Path, user_agent: str, epsg: int) -> np.ndarray:
    """Development only (`MAPCREATOR_KERB_LINES=live`): the lights in a box from the council's server, cached. A worker
    reads the mirror."""
    source = source_for(bbox, epsg)
    if source is None:
        return np.zeros((0, 5))
    folder = Path(cache_dir) / "kerb_lines"
    folder.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps([round(v) for v in bbox]).encode()).hexdigest()[:16]
    f = folder / f"{source}_{key}.json"
    if f.exists():
        got = json.loads(f.read_text())
    else:
        got = {LAUNCESTON_LIGHTS: launceston_lights, PERTH_LIGHTS: perth_lights,
               MORETON_BAY_LIGHTS: moreton_bay_lights}[source](bbox, user_agent)
        f.write_text(json.dumps(got))
    return np.array([(*row, 0)[:5] for row in got], dtype=float).reshape(-1, 5)
