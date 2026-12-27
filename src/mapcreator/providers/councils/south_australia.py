"""South Australian councils' kerbs and street trees, for the kerb lines' mirror (`kerb_lines`, `street_trees`): the City
of Adelaide's and Port Adelaide Enfield's kerbs, and Adelaide's, Burnside's and Prospect's trees. All are listed on
Data.SA (`data.sa.gov.au`) as Creative Commons Attribution 4.0, each record read 26 Dec 2026.

Everything here is in EPSG:28354 (GDA94 / MGA zone 54), the Australia region's CRS there.

**Kerbs.**
- **City of Adelaide, "Kerb and Water Table Network"** (dataset `kerb-and-water-table`): a zipped shapefile of 2,993
  lines, already in EPSG:28354. They follow the kerb edge of the council's own footpath polygons (median 0.00 m).
  `Kerb_Type` says what each is. A kerb with a water table (the gutter: KWTUPR upright, KWTROV rollover) or a driveway's
  crossover (DRVOVR, DRVWAY) is the road's edge. One without a gutter (KUPR, KROV) is nearly always a median's, 9 to
  14 m from the footpath, so it's an island's. A water table alone (WTABLE) isn't used: half run beside a kerb that's
  in the file too, and the rest are in depots and squares.
- **City of Port Adelaide Enfield, "Kerbs"** (dataset `kerbs-pae`, which links to the council's ArcGIS layer; the item
  itself gives no licence, the council's Data.SA record does): about 14,800 lines, 1,560 km. `CurbTypeDesc` has kerbs, an
  edge beam (flush with the road, so an unkerbed edge) and spoon drains (not used). A closed line runs round an island.

**Trees.**
- **City of Adelaide, "Street Trees"** (dataset `street-trees`): a CSV of 6,031 trees with their MGA coordinates, species
  and height in whole metres.
- **City of Burnside, "Burnside Street Trees"** (dataset `burnside-street-trees`, 2019): GeoJSON, 38,599 points with the
  species and a height band. A tree's height is spread evenly through its band by its id (`band_height`), so a row
  isn't all one height and a tree has the same one in every build.
- **City of Prospect, "Street Tree Species"** (dataset `city-of-prospect-street-tree-species`, 2016): a CSV of about 11,000
  points with a common name and no height. PROSPECT_NAMES gives the botanical name of those the families can't be told
  from (`core.species.street_family`).

Burnside's and Prospect's points are in longitude and latitude, taken as GDA2020 as OSM's are: read so they sit evenly
either side of OSM's roads, to 0.8 and 0.7 m. Neither council publishes kerbs, so their trees go beside the rule's.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import struct
import zipfile
from email.utils import parsedate_to_datetime
from functools import lru_cache

import numpy as np
import shapely

from mapcreator.providers.base import LONLAT_CRS

EPSG = 28354
_ADELAIDE = "https://s3.ap-southeast-2.amazonaws.com/dmzweb.adelaidecitycouncil.com/OpenData"
DATA_SA = "https://data.sa.gov.au/data"
ADELAIDE_KERBS_ZIP = f"{_ADELAIDE}/Kerb_and_Water_Table/Kerb_and_Water_Table.zip"
ADELAIDE_TREES_CSV = f"{_ADELAIDE}/Street_Trees/Street_Trees.csv"
BURNSIDE_DATASET, PROSPECT_DATASET = "burnside-street-trees", "city-of-prospect-street-tree-species"
PORT_ADELAIDE_LAYER = "https://services1.arcgis.com/o2uOINLfbzW2zEYE/arcgis/rest/services/Kerbs/FeatureServer/0"
PORT_ADELAIDE_PAGE = 2000  # the layer's maxRecordCount

_KERB, _EDGE, _ISLAND = "kerb", "edge", "island"  # `kerb_lines`' kinds (which imports this module's)
ADELAIDE_TYPES = {"KWTUPR": _KERB, "KWTROV": _KERB, "DRVOVR": _KERB, "DRVWAY": _KERB,
                  "KUPR": _ISLAND, "K-UPR": _ISLAND, "KROV": _ISLAND, "K-ROV": _ISLAND}
PORT_ADELAIDE_TYPES = {"KERB AND GUTTER": _KERB, "KERB AND GUTTER - MOUNTABLE": _KERB, "KERB ONLY - UPRIGHT": _KERB,
                       "KERB ONLY - MOUNTABLE": _KERB, "EDGE BEAM": _EDGE}
TALLEST_M = 45.0  # a street tree listed taller is a slip
NO_TREE = ("vacant", "stump")  # what Burnside's species says where nothing stands
NAMELESS = ("none", "null", "other", "not identified", "unknown sp.")
# Burnside's `TreeHeight`, as written, in metres. "5m" is taken as the band's edge, and 25 m as the tallest band's end.
BURNSIDE_BANDS = {"less than 5m": (3.0, 5.0), "5m": (4.0, 6.0), "5-10m": (5.0, 10.0), "10-20m": (10.0, 20.0),
                  "greater than 20m": (20.0, 25.0)}
PROSPECT_NAMES = {
    "american hackberry": "Celtis occidentalis", "camphor laurel": "Cinnamomum camphora",
    "chinese tallow tree": "Triadica sebifera", "continental": "Gleditsia triacanthos 'Continental'",
    "cypress pine": "Callitris", "fig": "Ficus", "golden rain tree": "Koelreuteria paniculata",
    "himalayan ash": "Fraxinus griffithii", "judas tree": "Cercis siliquastrum", "lilly pilly": "Syzygium",
    "liquid amber": "Liquidambar", "locust": "Robinia pseudoacacia", "mississipi sugar berry": "Celtis laevigata",
    "nettle tree": "Celtis australis", "pagoda": "Sophora japonica", "pagoda tree": "Sophora japonica",
    "peppercorn tree": "Schinus", "queensland box": "Lophostemon confertus",
    "ruby lace": "Gleditsia triacanthos 'Rubylace'", "she oak": "Allocasuarina",
    "southern huckleberry": "Celtis australis",  # as written; the southern hackberry
    "sunburst": "Gleditsia triacanthos 'Sunburst'", "tea tree": "Leptospermum", "weeping myall": "Acacia pendula",
    "white cedar": "Melia azedarach",
}


@lru_cache(maxsize=4)
def _file(url: str, user_agent: str) -> tuple[bytes, str | None]:
    """A whole file and the date the server says it last changed (ISO), fetched once a run."""
    from mapcreator.providers.councils.kerb_lines import _get

    r = _get(url, timeout=300.0, user_agent=user_agent)
    stamp = r.headers.get("last-modified")
    return r.content, parsedate_to_datetime(stamp).date().isoformat() if stamp else None


def data_sa_url(dataset: str, form: str, user_agent: str) -> str:
    """Where Data.SA has a dataset's newest file in format `form`, from its catalogue, so a file put up again is found."""
    from mapcreator.providers.councils.kerb_lines import _get

    r = _get(f"{DATA_SA}/api/3/action/package_show?id={dataset}", timeout=60.0, user_agent=user_agent)
    files = [f for f in r.json()["result"]["resources"]
             if str(f.get("format")).lower() == form.lower() and str(f.get("url")).startswith(f"{DATA_SA}/dataset/")]
    if not files:
        raise RuntimeError(f"Data.SA lists no {form} file for {dataset}")
    return max(files, key=lambda f: f.get("last_modified") or f.get("created") or "")["url"]


# -- kerbs -------------------------------------------------------------------------------------------------------------

def adelaide_lines(bbox=None, user_agent: str = "mapcreator mirror") -> list:
    """The City of Adelaide's kerbs, (kind, line) each, all of them or those meeting `bbox`."""
    out = adelaide_kerbs(_file(ADELAIDE_KERBS_ZIP, user_agent)[0])
    return out if bbox is None else [(k, ln) for k, ln in out if ln.intersects(shapely.box(*bbox))]


def adelaide_kerbs(data: bytes) -> list:
    """(kind, line) of each kerb in the zipped shapefile."""
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        stem = next(n for n in z.namelist() if n.lower().endswith(".shp"))[:-4]
        shapes, records = _polylines(z.read(f"{stem}.shp")), _dbf_column(z.read(f"{stem}.dbf"), "Kerb_Type")
    if len(shapes) != len(records):
        raise RuntimeError(f"Adelaide's kerbs: {len(shapes)} shapes but {len(records)} records")
    return [(ADELAIDE_TYPES[t], line) for parts, t in zip(shapes, records) if t in ADELAIDE_TYPES for line in parts]


def _polylines(shp: bytes) -> list[list]:
    """Each record's lines in a polyline shapefile (ESRI Shapefile Technical Description, 1998; types 3, 13 and 23)."""
    out, at = [], 100
    while at + 12 <= len(shp):
        words = struct.unpack(">i", shp[at + 4:at + 8])[0]
        body = shp[at + 8:at + 8 + 2 * words]
        at += 8 + 2 * words
        kind = struct.unpack("<i", body[:4])[0]
        if kind == 0:  # a null shape: a record with no line
            out.append([])
            continue
        if kind not in (3, 13, 23):
            raise ValueError(f"a shapefile of type {kind}, not lines")
        n_parts, n_points = struct.unpack("<ii", body[36:44])
        starts = [*struct.unpack(f"<{n_parts}i", body[44:44 + 4 * n_parts]), n_points]
        xy = np.frombuffer(body, "<f8", 2 * n_points, 44 + 4 * n_parts).reshape(-1, 2)
        out.append([shapely.LineString(xy[a:b]) for a, b in zip(starts, starts[1:]) if b - a >= 2])
    return out


def _dbf_column(dbf: bytes, name: str) -> list[str]:
    """One column of a dBASE table, as text, a value per record in the file (deleted ones too: the shapes keep theirs)."""
    n, header, size = struct.unpack("<IHH", dbf[4:12])
    at, field = 1, None  # a record's first byte is its deletion mark
    for k in range(32, header - 1, 32):
        if dbf[k] == 0x0D:
            break
        width = dbf[k + 16]
        if dbf[k:k + 11].split(b"\0")[0].decode("ascii") == name:
            field = (at, at + width)
        at += width
    if field is None:
        raise ValueError(f"no {name} column in the table")
    rows = (dbf[header + i * size:header + (i + 1) * size] for i in range(n))
    return [r[field[0]:field[1]].decode("utf-8", "replace").strip() for r in rows]


def port_adelaide_lines(bbox=None, user_agent: str = "mapcreator mirror") -> list:
    """Port Adelaide Enfield's kerbs and unkerbed edges, (kind, line) each, all of them or those meeting `bbox`."""
    from mapcreator.providers.councils.kerb_lines import _typed, layer_features

    got = _typed(layer_features(PORT_ADELAIDE_LAYER, "CurbTypeDesc", "1=1", EPSG, PORT_ADELAIDE_PAGE, bbox, user_agent,
                                "Port Adelaide Enfield's kerbs"), "CurbTypeDesc", PORT_ADELAIDE_TYPES)
    return [(_ISLAND if kind == _KERB and line.is_ring else kind, line) for kind, line in got]


# -- trees: rows of (asset, x, y, species, height, crown), as `street_trees`' other councils -----------------------------

def adelaide_trees(bbox=None, user_agent: str = "mapcreator mirror"):
    """The City of Adelaide's street trees, all of them or those in `bbox`: (rows, the file's date)."""
    data, modified = _file(ADELAIDE_TREES_CSV, user_agent)
    return _inside(adelaide_rows(data.decode("utf-8-sig", "replace")), bbox), modified


def adelaide_rows(text: str) -> list[tuple]:
    out = []
    for r in csv.DictReader(io.StringIO(text)):
        x, y = _number(r["Easting (Location/Map Coordinates)"]), _number(r["Northing (Location/Map Coordinates)"])
        if x is None or y is None:
            continue
        h = _number(r["Height (Inspection)"])
        out.append((r["Asset ID (Identifier)"], x, y, _name(r["Species Name (Inspection)"]),
                    h if h is not None and h <= TALLEST_M else None, None))
    return out


def burnside_trees(bbox=None, user_agent: str = "mapcreator mirror"):
    """The City of Burnside's street trees, all of them or those in `bbox`: (rows, the file's date)."""
    data, modified = _file(data_sa_url(BURNSIDE_DATASET, "GeoJSON", user_agent), user_agent)
    return _inside(burnside_rows(json.loads(data)), bbox), modified


def burnside_rows(collection: dict) -> list[tuple]:
    keep = []
    for f in collection["features"]:
        p, at = f["properties"], (f.get("geometry") or {}).get("coordinates")
        name = _name(p.get("BotanicalN"))
        if not at or (name or "").lower() in NO_TREE:
            continue
        tree = str(int(p["TreeID"])) if p.get("TreeID") is not None else f"{at[0]:.7f},{at[1]:.7f}"
        keep.append((tree, at[0], at[1], name, band_height(p.get("TreeHeight"), tree)))
    return _projected(keep)


def band_height(band: str | None, tree: str) -> float | None:
    """A height in Burnside's `band`, the same for a tree every time; None where the band says nothing."""
    span = BURNSIDE_BANDS.get(str(band or "").strip().lower())
    if span is None:
        return None
    share = int(hashlib.sha256(tree.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return round(span[0] + share * (span[1] - span[0]), 1)


def prospect_trees(bbox=None, user_agent: str = "mapcreator mirror"):
    """The City of Prospect's street trees, all of them or those in `bbox`: (rows, the file's date)."""
    data, modified = _file(data_sa_url(PROSPECT_DATASET, "CSV", user_agent), user_agent)
    return _inside(prospect_rows(data.decode("utf-8-sig", "replace")), bbox), modified


def prospect_rows(text: str) -> list[tuple]:
    keep = []
    for r in csv.DictReader(io.StringIO(text)):
        lon, lat = _number(r["Longitude"]), _number(r["Latitude"])
        if lon is None or lat is None or not (138.0 < lon < 139.0 and -35.5 < lat < -34.0):  # blank rows, and slips
            continue
        name = _name(" ".join(r["Species Name"].split()))
        keep.append((None, lon, lat, PROSPECT_NAMES.get((name or "").lower(), name), None))
    return _projected(keep)


def _projected(rows: list[tuple]) -> list[tuple]:
    """(asset, lon, lat, species, height) rows as mirror rows in EPSG."""
    from pyproj import Transformer

    if not rows:
        return []
    x, y = Transformer.from_crs(LONLAT_CRS, EPSG, always_xy=True).transform([r[1] for r in rows], [r[2] for r in rows])
    return [(a, float(xx), float(yy), sp, h, None) for (a, _, _, sp, h), xx, yy in zip(rows, x, y)]


def _inside(rows: list[tuple], bbox) -> list[tuple]:
    return rows if bbox is None else [r for r in rows if bbox[0] <= r[1] <= bbox[2] and bbox[1] <= r[2] <= bbox[3]]


def _name(v) -> str | None:
    v = str(v or "").strip()
    return None if not v or v.lower() in NAMELESS else v


def _number(v) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) and x != 0 else None
