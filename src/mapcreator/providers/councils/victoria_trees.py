"""Three Victorian councils' street trees, for the kerb lines' mirror (`street_trees`): the City of Greater Geelong's,
Latrobe City's (Traralgon, Morwell, Moe, Churchill and the valley's smaller towns) and the City of Wodonga's. Each
record's licence was read 27 Dec 2026. None of the three publishes kerbs under an open licence, so their trees go beside
the rule's, as the City of Melbourne's do (`core.street_trees.covered_near`).

- **Geelong, "Trees"** (the council's data portal, dataset `plaprodplacestreepoints_prod`, explore API v2.1; licence
  "CC BY 3" in the portal's own metadata, publisher City of Greater Geelong): 193,750 points with `genus`, `species`,
  `common`, `height` and `crown_width` in metres. The metadata's `modified` still says March 2019, but the list is kept up
  to date: 2,533 of its street trees were planted in 2026. Half the street trees were planted since 2014, so the heights
  are low (3 m in the middle case). `unittype` says where a tree stands: only the STREET ones (126,023) are taken, not
  those in parks, plantations and the grounds of council buildings.
- **Latrobe, "Tree Inventory"** (ArcGIS Online, CC BY 4.0, the item's `licenseInfo`): 63,609 trees with their genus,
  species, `height_m` and `canopy_m`, kept up to date (last edited December 2026). `park_tree` says which are in parks:
  the 35,786 others are taken. Nearly every tree has a height. Its `height_m` of 0 is a blank.
- **Wodonga, "Street and reserve trees"** (ArcGIS Online, CC BY 4.0, the item's `licenseInfo`): 94,577 trees, nothing
  saying which are street trees, so all are taken and `core.street_trees` places those standing in the road reserve, as
  it does the Gold Coast's. Where `treenotes` says that a height or a canopy is a "sample value" (nearly half of them,
  written as 1 or 1.3 m), the tree has none of its own here and its family's range sizes it.

Everything here is in EPSG:28355 (GDA94 / MGA zone 55), the Australia region's CRS there. Geelong's points are in longitude
and latitude, taken as GDA94: read so they sit evenly either side of OSM's roads to 0.5 m (0.8 m as GDA2020; 71,900 trees
beside 3,555 streets, 27 Dec 2026). The ArcGIS servers project the other two: Latrobe's sit evenly to 0.8 m and Wodonga's
to 0.3 m.
"""

from __future__ import annotations

import datetime as dt
import re

EPSG = 28355
PAGE = 1000  # both layers' maxRecordCount
GEELONG_PORTAL = ("https://www.geelongdataexchange.com.au/api/explore/v2.1/catalog/datasets/"
                  "plaprodplacestreepoints_prod")
GEELONG_EXPORT = f"{GEELONG_PORTAL}/exports/geojson"
GEELONG_FIELDS = ("tree_id", "common", "genus", "species", "unittype", "height", "crown_width")
GEELONG_STREET = "STREET"
GEELONG_CRS = 4283  # GDA94, in degrees
LATROBE_LAYER = ("https://services-ap1.arcgis.com/AtixmNNZDz8cwc9l/arcgis/rest/services/Tree_Inventory_Trees%20View/"
                 "FeatureServer/0")
LATROBE_FIELDS = "OBJECTID,asset_id,status,common_name,genus,species,height_m,canopy_m,park_tree"
WODONGA_LAYER = ("https://services-ap1.arcgis.com/w6r4LlwgJu8O0neQ/arcgis/rest/services/Street_and_reserve_trees/"
                 "FeatureServer/0")
WODONGA_FIELDS = "tree_OBJECTID,assetid,commonname,genus,species,height,canopy_cover,treenotes"
LAYERS = {"Latrobe": (LATROBE_LAYER, "OBJECTID", LATROBE_FIELDS, "park_tree = 'False'"),
          "Wodonga": (WODONGA_LAYER, "tree_OBJECTID", WODONGA_FIELDS, "1=1")}
TALLEST_M, WIDEST_M = 45.0, 35.0  # a tree listed taller, or a crown wider, is a slip
# What stands for a name in the lists where the tree has none.
NAMELESS = ("unknown", "unknown species", "not specified", "ornamentals", "native", "natives", "natives - mixed", "mixed",
            "other", "fruit tree", "native roadside vegetation")
SAMPLE = re.compile(r"(?P<of>[a-z ]+?) (?:is|are) sample value")  # Wodonga's note on a height or canopy nobody measured


def geelong_trees(bbox: tuple[float, float, float, float] | None = None, user_agent: str = "mapcreator mirror"):
    """The City of Greater Geelong's street trees, all of them or those in `bbox` (MGA55): (rows, modified), each row
    (asset, x, y, species, height, crown), and the date the portal last took the list in (ISO) or None. The portal's
    GeoJSON export in one request (about 126,000 points)."""
    from mapcreator.providers.councils.kerb_lines import _get

    info = _get(GEELONG_PORTAL, user_agent=user_agent).json()
    modified = (((info.get("metas") or {}).get("default") or {}).get("data_processed") or "")[:10] or None
    got = _get(GEELONG_EXPORT, {"select": ",".join(GEELONG_FIELDS), "where": geelong_where(bbox)}, timeout=600.0,
               user_agent=user_agent).json()
    return geelong_rows(got), modified


def geelong_where(bbox: tuple[float, float, float, float] | None) -> str:
    where = f"unittype = '{GEELONG_STREET}'"
    if bbox is None:
        return where
    from pyproj import Transformer

    back = Transformer.from_crs(EPSG, GEELONG_CRS, always_xy=True)
    lon, lat = back.transform([bbox[0], bbox[2], bbox[0], bbox[2]], [bbox[1], bbox[1], bbox[3], bbox[3]])
    return f"{where} AND in_bbox(geo_point_2d, {min(lat):.6f}, {min(lon):.6f}, {max(lat):.6f}, {max(lon):.6f})"


def geelong_rows(collection: dict) -> list[tuple]:
    """The portal's GeoJSON export as rows (asset, x, y, species, height, crown): its street trees only."""
    from pyproj import Transformer

    keep = []
    for f in collection.get("features") or []:
        p, at = f.get("properties") or {}, (f.get("geometry") or {}).get("coordinates") or ()
        if p.get("unittype") == GEELONG_STREET and len(at) >= 2 and None not in at[:2]:
            keep.append((p, float(at[0]), float(at[1])))
    if not keep:
        return []
    x, y = Transformer.from_crs(GEELONG_CRS, EPSG, always_xy=True).transform([k[1] for k in keep], [k[2] for k in keep])
    return [(_text(p.get("tree_id")), float(xx), float(yy), _name(p.get("genus"), p.get("species"), p.get("common")),
             _size(p.get("height"), TALLEST_M), _size(p.get("crown_width"), WIDEST_M))
            for (p, _, _), xx, yy in zip(keep, x, y)]


def latrobe_trees(bbox: tuple[float, float, float, float] | None = None, user_agent: str = "mapcreator mirror"):
    """Latrobe City's trees outside parks, all of them or those in `bbox` (MGA55): (rows, the layer's last edit)."""
    features, modified = _features("Latrobe", bbox, user_agent)
    return latrobe_rows(features), modified


def latrobe_rows(features: list[dict]) -> list[tuple]:
    return [(_text(a.get("asset_id")), x, y, _name(a.get("genus"), a.get("species"), a.get("common_name")),
             _size(a.get("height_m"), TALLEST_M), _size(a.get("canopy_m"), WIDEST_M))
            for a, x, y in _points(features) if a.get("park_tree") == "False" and a.get("status") == "Tree"]


def wodonga_trees(bbox: tuple[float, float, float, float] | None = None, user_agent: str = "mapcreator mirror"):
    """The City of Wodonga's trees, all of them or those in `bbox` (MGA55): (rows, the layer's last edit)."""
    features, modified = _features("Wodonga", bbox, user_agent)
    return wodonga_rows(features), modified


def wodonga_rows(features: list[dict]) -> list[tuple]:
    out = []
    for a, x, y in _points(features):
        made_up = " ".join(m["of"] for m in SAMPLE.finditer(str(a.get("treenotes") or "").lower()))
        out.append((_text(a.get("assetid")), x, y, _name(a.get("genus"), a.get("species"), a.get("commonname")),
                    None if "height" in made_up else _size(a.get("height"), TALLEST_M),
                    None if "canopy" in made_up else _size(a.get("canopy_cover"), WIDEST_M)))
    return out


def _features(council: str, bbox, user_agent: str) -> tuple[list[dict], str | None]:
    """A council's ArcGIS layer (LAYERS) as Esri JSON features in EPSG, all of it or what's in `bbox`, PAGE at a time by its
    object id, and its last edit (ISO date) or None."""
    from mapcreator.providers.councils.kerb_lines import _get

    layer, oid, fields, where = LAYERS[council]
    stamp = (_get(layer, {"f": "json"}, user_agent=user_agent).json().get("editingInfo") or {}).get("dataLastEditDate")
    out, last, more = [], 0, True
    while more:
        params = {"where": f"{where} AND {oid} > {last}", "outFields": fields, "returnGeometry": "true", "outSR": EPSG,
                  "f": "json", "resultRecordCount": PAGE, "orderByFields": oid}
        if bbox is not None:
            params |= {"geometry": ",".join(str(v) for v in bbox), "geometryType": "esriGeometryEnvelope", "inSR": EPSG,
                       "spatialRel": "esriSpatialRelIntersects"}
        page = _get(f"{layer}/query", params, user_agent=user_agent).json()
        if "error" in page or "features" not in page:
            raise RuntimeError(f"{council}'s street trees query failed: {str(page.get('error'))[:200]}")
        out += page["features"]
        last = page["features"][-1]["attributes"][oid] if page["features"] else last
        more = bool(page.get("exceededTransferLimit") and page["features"])
    return out, dt.datetime.fromtimestamp(stamp / 1000, dt.timezone.utc).date().isoformat() if stamp else None


def _points(features: list[dict]):
    """(attributes, x, y) of each feature with a point."""
    for f in features:
        g = f.get("geometry") or {}
        if g.get("x") not in (None, "NaN") and g.get("y") not in (None, "NaN"):
            yield f.get("attributes") or {}, float(g["x"]), float(g["y"])


def _name(genus, species, common) -> str | None:
    """A tree's botanical name, else its common one, else None. Geelong's are in capitals, which `core.species.
    street_family` reads as well as any."""
    genus, species, common = _text(genus), _text(species), _text(common)
    if (genus or "").lower() in NAMELESS:
        genus = species = None
    if genus:
        return genus if species is None or species.lower() == genus.lower() else f"{genus} {species}"
    return None if (common or "").lower() in NAMELESS else common


def _size(v, most: float) -> float | None:
    from mapcreator.providers.councils.street_trees import _number

    x = _number(v)
    return x if x is not None and x <= most else None


def _text(v) -> str | None:
    v = " ".join(str(v).split()) if v is not None else ""
    return v or None
