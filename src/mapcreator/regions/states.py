"""Coarse outlines of the states whose own vegetation maps the mainland's ground classes use (`core.landcover`), in
longitude and latitude, to say whether a road may be in one when its map isn't mirrored (a warning, nothing more).

They follow the Murray (Victoria and NSW), the 29th parallel and the border rivers (NSW and Queensland), and the
141st and 138th meridians and the 26th parallel (Queensland, South Australia and the Northern Territory) at about
0.3 degree (`COARSE_DEG`), and run out to sea, so a road within a few kilometres of a border may be counted in both states. With
a map mirrored, the map itself says where it has data.
"""

from __future__ import annotations

import numpy as np
import shapely

COARSE_DEG = 0.3

# The Murray, upstream from the South Australian border to its source, then the straight line to Cape Howe.
_MURRAY = [(140.96, -34.02), (141.5, -34.13), (142.16, -34.18), (142.5, -34.6), (142.77, -34.58), (143.2, -35.0),
           (143.56, -35.34), (144.13, -35.63), (144.75, -36.12), (145.2, -35.85), (145.6, -35.85), (146.0, -36.01),
           (146.4, -36.0), (146.9, -36.08), (147.4, -36.02), (147.95, -36.1), (148.15, -36.6), (148.2, -36.8),
           (149.98, -37.505)]
VICTORIA = shapely.Polygon(_MURRAY + [(150.5, -37.8), (150.5, -39.6), (140.96, -39.6)])
# NSW (with the ACT): the 29th parallel, the border rivers and ranges to Point Danger, the sea, the Murray.
_QLD_NSW = [(140.99, -29.0), (148.95, -29.0), (149.5, -28.6), (150.4, -28.65), (151.0, -28.85), (151.6, -28.95),
            (152.0, -28.55), (152.5, -28.35), (153.0, -28.25), (153.55, -28.16), (154.5, -28.16)]
NSW = shapely.Polygon(_QLD_NSW + [(154.5, -37.8), (150.5, -37.8)] + _MURRAY[::-1])
# The ACT, inside NSW's outline: its border runs along the ranges and is followed no closer than 0.05 degree.
ACT = shapely.Polygon([(149.12, -35.10), (149.27, -35.22), (149.42, -35.31), (149.35, -35.37), (149.21, -35.36),
                       (149.13, -35.45), (149.18, -35.60), (149.12, -35.94), (149.00, -35.94), (148.80, -35.76),
                       (148.74, -35.55), (148.76, -35.32), (148.80, -35.28)])
# Queensland, with Torres Strait: the NSW border, the 141st meridian north to the 26th parallel, west to the 138th
# meridian, north through the Gulf to 9 degrees south (Torres Strait's islands, short of Papua New Guinea), then the
# sea.
QUEENSLAND = shapely.Polygon(_QLD_NSW[::-1] + [(140.99, -26.0), (138.0, -26.0), (138.0, -9.0), (154.5, -9.0)])

# Western Australia: the 129th meridian, and the sea round the rest.
WESTERN_AUSTRALIA = shapely.box(112.0, -36.0, 129.0, -13.0)

# South Australia: the 129th to the 141st meridian, the 26th parallel and the sea.
SOUTH_AUSTRALIA = shapely.box(129.0, -38.5, 141.0, -26.0)


def may_be_in(area: shapely.Polygon, lon: np.ndarray, lat: np.ndarray, margin: float = 0.0) -> bool:
    """Whether any of the points is inside a state's coarse outline, or within `margin` degrees of it."""
    if margin:
        return bool(shapely.dwithin(area, shapely.points(np.asarray(lon, float), np.asarray(lat, float)), margin).any())
    return bool(shapely.contains_xy(area, np.asarray(lon, float), np.asarray(lat, float)).any())
