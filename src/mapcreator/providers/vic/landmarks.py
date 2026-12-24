"""Victoria's silos from Vicmap Features of Interest (CC BY 4.0), by bounding box, as `core.landmarks.Landmark`s.

Points only: a silo's width comes from the gap to its neighbour (`core.landmarks.complete`) and its height is an
estimate. Vicmap's other points of the kind aren't read: its "tower" says nothing of what sort of tower it is, and the
state's wind turbine layer is planning data, with farms never built among those that are. OpenStreetMap has both
(`providers.osm.landmarks`).
"""

from __future__ import annotations

import numpy as np

from mapcreator.config import Settings
from mapcreator.core import landmarks as lm
from mapcreator.providers import parcels
from mapcreator.providers.base import Attribution

ATTRIBUTION = Attribution(
    dataset="Vicmap Features of Interest",
    holder="© Copyright State Government of Victoria",
    licence="CC BY 4.0",
    licence_url="https://creativecommons.org/licenses/by/4.0/",
)
SOURCE = "Vicmap"
URL = "https://opendata.maps.vic.gov.au/geoserver/wfs"
LAYER = "open-data-platform:foi_point"
PAGE = 5000


def landmarks(bbox: tuple[float, float, float, float], epsg: int, settings: Settings) -> list[lm.Landmark]:
    """The silos in the box, in EPSG:`epsg`."""
    return from_features(parcels.wfs_features(URL, LAYER, bbox, epsg, "ufi,feature_subtype,name_label,geom", settings,
                                              cache="vic_landmarks", page=PAGE, sort_by="ufi"))


def from_features(features: list[dict]) -> list[lm.Landmark]:
    out = []
    for f in features:
        p, g = f.get("properties") or {}, f.get("geometry") or {}
        if str(p.get("feature_subtype") or "").strip().lower() != "silo" or not g.get("coordinates"):
            continue
        # A MultiPoint of one.
        out.append(lm.Landmark(lm.SILO, np.ravel(np.asarray(g["coordinates"], float))[:2],
                               name=str(p.get("name_label") or "").strip().title(), ref=f"silo {p.get('ufi')}",
                               source=SOURCE))
    return out
