"""Coarse outlines of the states whose own vegetation maps the mainland's ground classes use (`core.landcover`), in
longitude and latitude, to say whether a road may be in one when its map isn't mirrored (a warning, nothing more).

They follow the Murray (Victoria and NSW) and the 29th parallel and the border rivers (NSW and Queensland) at about
0.3 degree, and run out to sea, so a road within a few kilometres of a border may be counted in both states. With
a map mirrored, the map itself says where it has data.
"""

from __future__ import annotations

import numpy as np
import shapely

# The Murray, upstream from the South Australian border to its source, then the straight line to Cape Howe.
_MURRAY = [(140.96, -34.02), (141.5, -34.13), (142.16, -34.18), (142.5, -34.6), (142.77, -34.58), (143.2, -35.0),
           (143.56, -35.34), (144.13, -35.63), (144.75, -36.12), (145.2, -35.85), (145.6, -35.85), (146.0, -36.01),
           (146.4, -36.0), (146.9, -36.08), (147.4, -36.02), (147.95, -36.1), (148.15, -36.6), (148.2, -36.8),
           (149.98, -37.505)]
VICTORIA = shapely.Polygon(_MURRAY + [(150.5, -37.8), (150.5, -39.6), (140.96, -39.6)])
# NSW (with the ACT): the 29th parallel, the border rivers and ranges to Point Danger, the sea, the Murray.
NSW = shapely.Polygon([(140.99, -29.0), (148.95, -29.0), (149.5, -28.6), (150.4, -28.65), (151.0, -28.85),
                       (151.6, -28.95), (152.0, -28.55), (152.5, -28.35), (153.0, -28.25), (153.55, -28.16),
                       (154.5, -28.16), (154.5, -37.8), (150.5, -37.8)] + _MURRAY[::-1])


def may_be_in(area: shapely.Polygon, lon: np.ndarray, lat: np.ndarray) -> bool:
    """Whether any of the points is inside a state's coarse outline."""
    return bool(shapely.contains_xy(area, np.asarray(lon, float), np.asarray(lat, float)).any())
