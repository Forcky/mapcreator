"""Councils' street lights, at their own places: the City of Launceston's and the City of Perth's, for
`core.street_lights`, read from the kerb lines' mirror.

- **City of Launceston Light_Poles** (ArcGIS Online, item "RoadAssets", CC BY 4.0, credited "City of Launceston", read
  26 Dec 2026): layer 2 of `services.arcgis.com/yeXpdyjk3azbqItW/arcgis/rest/services/RoadAssets/FeatureServer`, 1,642
  poles in EPSG:28355, a median 2.3 m from a kerb. Most were digitised in 2013, the rest since 2018. It covers the
  middle of the city, not every suburb.
- **City of Perth Street Lights** (ArcGIS Online, CC BY 4.0, credited "City of Perth", read 26 Dec 2026): layer 0 of
  `services7.arcgis.com/v8XBa2naYNQGOjlG/arcgis/rest/services/INF_PWR_LIGHTING_TVW_PV`, 4,304 of every kind, asked for in
  EPSG:28350. `LIGHT_CATEGORY` (cut to ten letters in the data) says which stand on a pole of their own (`PERTH_POLES`,
  2,459 of them); bollards, uplights, lights on walls or wires, floodlights and switchboards aren't taken, nor are the
  343 "Anodised A", as what they are isn't said.

Neither says how high a light is or how far its arm reaches: those are NaN here, and `core.street_lights.with_columns`
gives such a column its road's usual ones. A pole-top light has no arm, and is POST_TOP_M high (an estimate).

**Hobart's "Street_Lighting" isn't used**: its item says CC BY, but a field says its places came from Google Maps.

Not fetched by a build: the kerb lines' mirror job (`scripts/mirror_kerb_lines.py`) writes them into the councils'
SQLite file (`kerb_lines` in the settings): table `street_lights` (id, source, x, y, height and arm in metres or NULL, in
the source's CRS) with an R*Tree. A mirror from before they were added has none, and the spacing rule lights the road.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from pathlib import Path

import numpy as np

from mapcreator.providers.base import Attribution
from mapcreator.providers.councils import kerb_lines as kl

FORMAT_VERSION = 1
LAUNCESTON_LIGHTS = "launceston_lights"
PERTH_LIGHTS = "perth_lights"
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
}
# Each source's extent (26 Dec 2026) and 200 m more, (EPSG, box) in that CRS. One source a CRS.
AREAS = {
    LAUNCESTON_LIGHTS: (28355, (500100.0, 5406300.0, 525400.0, 5433800.0)),
    PERTH_LIGHTS: (28350, kl.AREAS[kl.PERTH]),
}
LAUNCESTON_LAYER = f"{kl.LAUNCESTON_ASSETS}/2"
PERTH_LAYER = f"{kl.PERTH_SERVICES}/INF_PWR_LIGHTING_TVW_PV/FeatureServer/0"
PAGE = 1000
POST_TOP_M = 5.0
UNKNOWN = (math.nan, math.nan)
# `LIGHT_CATEGORY`, as far as the data has it -> (height, arm).
PERTH_POLES = {"Multi-func": UNKNOWN, "Pole singl": UNKNOWN, "Pole doubl": UNKNOWN, "Pole Quad": UNKNOWN,
               "Pole top m": (POST_TOP_M, 0.0), "Heritage l": (POST_TOP_M, 0.0)}


def source_for(bbox: tuple[float, float, float, float], epsg: int) -> str | None:
    """The source whose area a box (in `epsg`) reaches into, if any."""
    x0, y0, x1, y1 = bbox
    return next((k for k, (e, (a, b, c, d)) in AREAS.items()
                 if e == epsg and x0 <= c and x1 >= a and y0 <= d and y1 >= b), None)


# -- reading the mirror ------------------------------------------------------------------------------------------------

def read(path: str | Path, bbox: tuple[float, float, float, float], epsg: int) -> np.ndarray | None:
    """The mirror's lights in `bbox` (in `epsg`), a row each: x, y, height, arm (NaN where not known); None where the
    mirror has none (written before they were added). The file is opened read-only and immutable."""
    source = source_for(bbox, epsg)
    uri = f"file:{Path(path).as_posix()}?mode=ro&immutable=1"
    con = sqlite3.connect(uri, uri=True)
    try:
        version = con.execute("SELECT value FROM meta WHERE key = 'street_lights_format_version'").fetchone()
        if version is None:
            return None
        if int(version[0]) != FORMAT_VERSION:
            raise ValueError(f"street lights in {path}: format {version[0]} isn't {FORMAT_VERSION}; mirror again")
        rows = con.execute(
            "SELECT t.x, t.y, t.height, t.arm FROM street_lights_rtree r JOIN street_lights t ON t.id = r.id "
            "WHERE t.source = ? AND r.maxx >= ? AND r.minx <= ? AND r.maxy >= ? AND r.miny <= ? ORDER BY t.id",
            (source, bbox[0], bbox[2], bbox[1], bbox[3])).fetchall()
    finally:
        con.close()
    return np.array(rows, dtype=float).reshape(-1, 4)  # NULL becomes NaN


# -- writing (the mirror job) ------------------------------------------------------------------------------------------

def write_tables(con: sqlite3.Connection, lights: dict[str, list], meta: dict[str, dict]) -> None:
    """Add the lights' tables to a mirror being written (`kerb_lines.write_mirror`): `lights` is each source's list of
    (x, y, height, arm), `meta` its url, licence and dates."""
    con.executescript("""
        CREATE TABLE street_lights (id INTEGER PRIMARY KEY, source TEXT, x REAL, y REAL, height REAL, arm REAL);
        CREATE VIRTUAL TABLE street_lights_rtree USING rtree(id, minx, maxx, miny, maxy);
    """)
    con.execute("INSERT INTO meta VALUES ('street_lights_format_version', ?)", (str(FORMAT_VERSION),))
    k = 0
    for name, rows in lights.items():
        m = meta.get(name, {})
        con.execute("INSERT INTO sources VALUES (?, ?, ?, ?, ?, ?)",
                    (name, m.get("url"), m.get("licence"), m.get("fetched"), m.get("modified"), len(rows)))
        for x, y, height, arm in rows:
            k += 1
            con.execute("INSERT INTO street_lights VALUES (?, ?, ?, ?, ?, ?)",
                        (k, name, x, y, *(None if math.isnan(v) else v for v in (height, arm))))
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


def live(bbox: tuple[float, float, float, float], cache_dir: Path, user_agent: str, epsg: int) -> np.ndarray:
    """Development only (`MAPCREATOR_KERB_LINES=live`): the lights in a box from the council's server, cached. A worker
    reads the mirror."""
    source = source_for(bbox, epsg)
    if source is None:
        return np.zeros((0, 4))
    folder = Path(cache_dir) / "kerb_lines"
    folder.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps([round(v) for v in bbox]).encode()).hexdigest()[:16]
    f = folder / f"{source}_{key}.json"
    if f.exists():
        got = json.loads(f.read_text())
    else:
        got = {LAUNCESTON_LIGHTS: launceston_lights, PERTH_LIGHTS: perth_lights}[source](bbox, user_agent)
        f.write_text(json.dumps(got))
    return np.array(got, dtype=float).reshape(-1, 4)
