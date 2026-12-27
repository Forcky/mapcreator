"""OpenStreetMap's benches, bins, post boxes, phone boxes, picnic tables and flagpoles (ODbL), from the local index.

The index keeps them as "street_item" points (`features.KINDS`): 53,565 benches in Australia, 18,354 bins, 18,053 picnic tables,
6,671 phone boxes, 5,811 post boxes and 2,087 flagpoles (14 Dec 2026). Beside a main road in a town that's about one a
kilometre within 20 m. Only those in the open and on the ground are given."""

from __future__ import annotations

import numpy as np

from mapcreator.core import street_items as core
from mapcreator.core.section import _parse_metres
from mapcreator.core.street_items import Item
from mapcreator.providers.osm import features
from mapcreator.providers.osm.car_parks import GONE

KINDS = {("amenity", "bench"): core.BENCH, ("amenity", "waste_basket"): core.BIN, ("amenity", "post_box"): core.POST_BOX,
         ("amenity", "telephone"): core.PHONE, ("leisure", "picnic_table"): core.PICNIC, ("man_made", "flagpole"): core.FLAGPOLE}
POINTS = ("N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW")


def bearing(text: str | None) -> float | None:
    """Degrees from north of a `direction` tag ("90", "NE"), or None for one that isn't one way ("90-270", "both")."""
    text = (text or "").strip().rstrip("°").upper()
    if text in POINTS:
        return 22.5 * POINTS.index(text)
    try:
        value = float(text)
    except ValueError:
        return None
    return value % 360.0 if np.isfinite(value) else None


def street_items(settings, bbox: tuple[float, float, float, float], epsg: int) -> list[Item]:
    """What stands in `bbox` (EPSG:`epsg`). An index from before they were kept raises `index.IndexUnavailable`
    (`features.query`)."""
    out = []
    for f in features.query(settings.osm_index, "street_item", bbox, epsg):
        t = f.tags
        kind = next((k for (key, value), k in KINDS.items() if t.get(key) == value), None)
        if (kind is None or t.get("indoor", "no") != "no" or t.get("location", "outdoor") not in ("outdoor", "surface", "overground")
                or t.get("layer", "0").lstrip("+") not in ("0", "") or t.get("level", "0").strip() not in ("0", "")
                or any(t.get(k, "no") != "no" for k in GONE)):
            continue
        p = f.shape.centroid
        out.append(Item((p.x, p.y), kind, bearing(t.get("direction")), t.get("backrest") != "no",
                        _parse_metres(t.get("height")) if kind == core.FLAGPOLE else None))
    return out
