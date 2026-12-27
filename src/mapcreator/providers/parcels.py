"""The mainland states' land parcels, for the footpath's back edge on a kerbed town road (`core.kerbs`).

Tasmania has its own (`providers.tas_list.cadastre`, on the Tasmanian region). The mainland is one region per MGA
zone, so a box there is first placed in a state by the states' coarse outlines (`regions.states`), and each state
whose outline it touches is asked for its parcels, in the region's CRS:
- Victoria: Vicmap Property's parcels (`providers.vic.cadastre`), CC BY 4.0.
- Queensland: the DCDB's cadastral parcels (`providers.qld.cadastre`), CC BY 4.0.
- New South Wales: Spatial Services' cadastral lots (`providers.nsw.cadastre`), CC BY 4.0.
- The ACT: its blocks (`providers.act.assets`), CC BY 4.0, from a local mirror where one is configured.

A box in no state with a cadastre (South Australia, Western Australia, the Northern Territory) gets None, and its
footpaths take the standard widths. Each state's parcels are credited only where it gave some (`Parcels.attributions`).

Only parcels' shapes are asked for, with the one field that says whether a parcel is a road, water or an easement
rather than land beside the reserve: never owners, titles or valuations. They're cached a box at a time, and only a
complete answer is cached.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass

import httpx
import shapely

from mapcreator.config import Settings
from mapcreator.providers import cache as cache_io
from mapcreator.providers import refused
from mapcreator.providers.base import Attribution


class Parcels(list):
    """Land parcels (shapely polygons) and the sources they came from, to be credited."""

    def __init__(self, polygons=(), attributions: tuple[Attribution, ...] = ()):
        super().__init__(polygons)
        self.attributions = tuple(attributions)


class ServiceError(RuntimeError):
    """The service answered, but not with features."""


@dataclass(frozen=True)
class Cadastre:
    """One state's parcels: `lots(bbox, epsg, settings)` gives the land beside a road reserve in the box (the
    region's CRS), as polygons in that CRS. `area` names the state's outline in `regions.states`."""

    name: str
    area: str
    lots: Callable[[tuple, int, Settings], list]
    attribution: Attribution


def _get(url: str, params: dict, settings: Settings, what: str, tries: int = 4) -> httpx.Response:
    for attempt in range(tries):
        try:
            r = httpx.get(url, params=params, timeout=90, headers={"User-Agent": settings.user_agent})
            r.raise_for_status()
            return r
        except httpx.HTTPError as e:
            if attempt == tries - 1 or refused.by_proxy(e):
                raise
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"unreachable ({what})")


def cache_path(settings: Settings, name: str, bbox, epsg: int, extra: str = ""):
    key = hashlib.sha256(json.dumps([epsg, [round(v) for v in bbox], extra]).encode()).hexdigest()[:16]
    return settings.cache_dir / name / f"{key}.json"


def arcgis_features(url: str, bbox, epsg: int, out_fields: str, settings: Settings, *, cache: str, page: int,
                    where: str = "1=1", order_by: str = "objectid", decimals: int | None = None,
                    tries: int = 4) -> list[dict]:
    """An ArcGIS MapServer layer's features (Esri JSON) intersecting the box, in `epsg`, paged and cached. ArcGIS
    reports a failed query as HTTP 200 with an "error" object, which raises `ServiceError` after the retries. A page
    can come back a feature or two short of `page` with more to come (Queensland's DCDB), so the paging follows
    `exceededTransferLimit`, ordered by `order_by` so the pages don't overlap. `decimals` rounds the
    coordinates, which halves the answer; `tries` is how often a request is made in all."""
    path = cache_path(settings, cache, bbox, epsg, out_fields + where)
    features = cache_io.read_json(path)
    if features is not None:
        return features
    features, offset = [], 0
    while True:
        params = {
            "geometry": json.dumps({"xmin": bbox[0], "ymin": bbox[1], "xmax": bbox[2], "ymax": bbox[3],
                                    "spatialReference": {"wkid": epsg}}),
            "geometryType": "esriGeometryEnvelope", "inSR": epsg, "spatialRel": "esriSpatialRelIntersects",
            "where": where, "outFields": out_fields, "returnGeometry": "true", "outSR": epsg, "f": "json",
            "resultOffset": offset, "resultRecordCount": page, "orderByFields": order_by,
        }
        if decimals is not None:
            params["geometryPrecision"] = decimals
        for attempt in range(tries):
            try:
                got = _get(f"{url}/query", params, settings, url, tries).json()
                if "error" in got or "features" not in got:
                    raise ServiceError(f"{url} query failed: {str(got.get('error'))[:200]}")
                break
            except (ServiceError, ValueError):
                if attempt == tries - 1:
                    raise
                time.sleep(5 * (attempt + 1))
        batch = got.get("features", [])
        features.extend(batch)
        if not got.get("exceededTransferLimit") or not batch:
            break
        offset += len(batch)
    cache_io.write_json(path, features)  # only a complete answer is cached
    return features


def wfs_features(url: str, type_name: str, bbox, epsg: int, properties: str, settings: Settings, *, cache: str | None,
                 page: int, sort_by: str) -> list[dict]:
    """A WFS 2.0 feature type's features (GeoJSON) intersecting the box, in `epsg`, paged with startIndex and
    cached (`cache` None: not, where the caller keeps its own). GeoServer reports a failed request as an XML exception, which raises `ServiceError` after the retries."""
    path = cache_path(settings, cache, bbox, epsg, type_name + properties) if cache else None
    features = cache_io.read_json(path) if path else None
    if features is not None:
        return features
    features, start = [], 0
    while True:
        params = {
            "service": "WFS", "version": "2.0.0", "request": "GetFeature", "typeNames": type_name,
            "outputFormat": "application/json", "srsName": f"EPSG:{epsg}",
            "bbox": f"{bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]},urn:ogc:def:crs:EPSG::{epsg}",
            "propertyName": properties, "count": page, "startIndex": start, "sortBy": sort_by,
        }
        for attempt in range(4):
            try:
                got = _get(url, params, settings, type_name).json()
                if "features" not in got:
                    raise ServiceError(f"{type_name} query failed: {str(got)[:200]}")
                break
            except (ServiceError, ValueError):
                if attempt == 3:
                    raise
                time.sleep(5 * (attempt + 1))
        batch = got.get("features") or []
        features.extend(batch)
        matched = got.get("numberMatched")
        if not batch or (len(features) >= matched if isinstance(matched, int) else len(batch) < page):
            break
        start += len(batch)
    if path:
        cache_io.write_json(path, features)
    return features


def polygons(geom: shapely.Geometry | None) -> list[shapely.Polygon]:
    """A parcel's polygons, each part its own, valid and non-empty."""
    if geom is None or geom.is_empty:
        return []
    if not geom.is_valid:
        geom = shapely.make_valid(geom)
    return [p for p in shapely.get_parts(geom) if p.geom_type == "Polygon" and not p.is_empty]


def lots(bbox, epsg: int, settings: Settings, cadastres: tuple[Cadastre, ...]) -> Parcels | None:
    """The land parcels beside a road reserve in the box, from each state whose outline the box touches; None where
    the box is in no state with a cadastre."""
    import numpy as np
    from pyproj import Transformer

    from mapcreator.providers.base import LONLAT_CRS
    from mapcreator.regions import states

    x0, y0, x1, y1 = bbox
    xs, ys = np.array([x0, x1, x1, x0, (x0 + x1) / 2]), np.array([y0, y0, y1, y1, (y0 + y1) / 2])
    lon, lat = Transformer.from_crs(epsg, LONLAT_CRS, always_xy=True).transform(xs, ys)
    asked = [c for c in cadastres if states.may_be_in(getattr(states, c.area), lon, lat)]
    if not asked:
        return None
    out, credits = Parcels(), []
    for c in asked:
        got = c.lots(bbox, epsg, settings)
        if got:
            out.extend(got)
            credits.append(c.attribution)
    out.attributions = tuple(credits)
    return out
