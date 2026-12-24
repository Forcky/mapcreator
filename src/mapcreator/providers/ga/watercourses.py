"""Geoscience Australia's Surface Hydrology lines (CC BY 4.0): which of the mainland's watercourses run all year.

OpenStreetMap maps a wide river's banks as an area, but many well-known narrower ones only as a line, which seldom says
whether the river holds water all year (`providers.osm.waterways` leaves those dry). The national map does say so:
`PERENNIALITY`, on the states' own surveys at 1:25,000 to 1:250,000 (`Surface_Hydrology/MapServer/3`, Regional).

Only the perennial ones are read: `Watercourse` lines, and the `Connector` lines that run down the middle of a river wide
enough to have both banks mapped (all of the Yarra at Warrandyte). Canals and pipelines have no perenniality. The lines
have no width, so the one drawn is an estimate, by the map's `HIERARCHY`. Nothing here is joined with OSM's
line of the same river: this map's line is drawn, not OSM's, where OSM has no water area (`beside`).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import shapely

from mapcreator.config import Settings
from mapcreator.core.water import Mapped
from mapcreator.providers import parcels
from mapcreator.providers.base import Attribution

ATTRIBUTION = Attribution(
    dataset="Surface Hydrology Lines (Regional): rivers that run all year (their widths are estimates)",
    holder="© Commonwealth of Australia (Geoscience Australia) 2016, and the AusHydro contributors",
    licence="CC BY 4.0",
    licence_url="https://creativecommons.org/licenses/by/4.0/",
)
SOURCE = "ga_watercourses"
URL = "https://services.ga.gov.au/gis/rest/services/Surface_Hydrology/MapServer/3"
PAGE = 1000  # the layer answers at most 2,000 features a request
WIDTH_M = {"Major": 8.0, "Minor": 3.0}  # estimated
OFF_M = 20.0  # a line lies a median 8 m, 22 m at the 90th percentile, from OSM's along the Kangaroo River (NSW)
CLEAR_M = 40.0  # a line this near OSM's own water is that river again, drawn a little off


def watercourses(bbox: tuple[float, float, float, float], epsg: int, settings: Settings) -> list[Mapped]:
    """The perennial watercourses crossing the box (EPSG:`epsg`), at an estimated width."""
    out = []
    for f in parcels.arcgis_features(URL, bbox, epsg, "featuretype,perenniality,hierarchy", settings,
                                     cache="ga_watercourses", page=PAGE,
                                     where="featuretype IN ('Watercourse', 'Connector') AND perenniality = 'Perennial'"):
        a = {k.lower(): v for k, v in (f.get("attributes") or {}).items()}
        width = WIDTH_M.get(a.get("hierarchy"))
        for path in (f.get("geometry") or {}).get("paths") or []:
            line = shapely.LineString([p[:2] for p in path]) if len(path) > 1 else None
            if width and line is not None and line.length > 0:
                out.append(Mapped(line, flowing=True, width_m=width, off_m=OFF_M, source=SOURCE))
    return out


def beside(lines: list[Mapped], known: shapely.Geometry | None, wet: shapely.Geometry | None = None) -> list[Mapped]:
    """The lines less what lies within CLEAR_M of `known`: the water another map has there, or says is dry. Where one
    ends that way beside water that's drawn (`wet`), it goes straight on into it, so the river has no gap."""
    if known is None or known.is_empty:
        return lines
    near, out = known.buffer(CLEAR_M), []
    for m in lines:
        for p in shapely.get_parts(m.shape.difference(near)):
            if p.length <= 0:
                continue
            xy = shapely.get_coordinates(p)
            for end in (0, -1) if wet is not None and not wet.is_empty else ():
                at = shapely.Point(xy[end])
                if at.distance(wet) <= CLEAR_M + 1.0:
                    to = shapely.get_coordinates(shapely.shortest_line(at, wet))[-1]
                    xy = np.vstack([to, xy] if end == 0 else [xy, to])
            out.append(replace(m, shape=shapely.LineString(xy)))
    return out
