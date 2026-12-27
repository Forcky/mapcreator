"""OpenStreetMap's mapped street lights (`highway=street_lamp`), from the local index (`osm.features`' "street_lamp"
kind), for `core.street_lights.with_traced`.

Each is a point someone traced or surveyed: 106,704 of them in Australia (14 December 2026), whole suburbs in some places
and none in most. Where OSM gives a height it's used, and one mapped as standing straight (`lamp_mount=straight_mast`) has
no arm; what isn't said is NaN, and the road's class gives it.

Left out: lights on walls, wires, bollards or traffic signs, floodlights, the tall masts over interchanges
(`lamp_mount=high_mast`), and any in a tunnel, indoors or disused.
"""

from __future__ import annotations

import math

import numpy as np

from mapcreator.providers.osm import features

KIND = "street_lamp"
NOT_A_COLUMN = {"lamp_mount": {"wall", "wall_mounted", "bollard", "ground", "high_mast", "wire", "suspended", "ceiling"},
                "support": {"wall", "wall_mounted", "bollard", "bollards", "traffic_sign", "wire", "suspended", "ceiling",
                            "tunnel", "bridge"},
                "lamp_type": {"floodlight"}, "location": {"indoor", "underground"}}


def query(index_path, bbox: tuple[float, float, float, float], epsg: int) -> np.ndarray:
    """The lights in a box (in EPSG:`epsg`), a row each: e, n, height, arm (metres, NaN where not known). An index built
    without them raises `index.IndexUnavailable`."""
    return np.array([(f.shape.x, f.shape.y, _height(f.tags), 0.0 if f.tags.get("lamp_mount") == "straight_mast" else math.nan)
                     for f in features.query(index_path, KIND, bbox, epsg) if on_a_column(f.tags)], float).reshape(-1, 4)


def on_a_column(tags: dict[str, str]) -> bool:
    """Whether a street light stands on a column (or a pole) of its own beside a road."""
    return not (any(tags.get(k) in values for k, values in NOT_A_COLUMN.items())
                or any(tags.get(k, "no") != "no" for k in ("disused", "abandoned", "indoor", "tunnel")))


def _height(tags: dict[str, str]) -> float:
    """OSM's `height` in metres, NaN where it has none, or 0, or it isn't a plain number."""
    try:
        height = float(str(tags.get("height", "")).removesuffix("m").strip())
    except ValueError:
        return math.nan
    return height if 0 < height < math.inf else math.nan
