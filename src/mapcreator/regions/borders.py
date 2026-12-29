"""Countries' land, where the box round one holds another's (`land`): their outer borders within 120 m of OpenStreetMap's
(admin_level 2, 21 Dec 2026; © OpenStreetMap contributors, ODbL 1.0), kept in `border_lines` as `scripts/make_borders.py`
wrote them.

A line is its points' longitudes and latitudes in ten-thousandths of a degree, each less the one before it, in base 32 with
the lowest digits first: a character of DIGITS is a digit, and 32 more where another follows. A number's sign is its lowest
bit.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

import numpy as np
import shapely

DIGITS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_"
UNIT = 1e4


def packed(points: Sequence[Sequence[float]]) -> str:
    whole = np.round(np.asarray(points, float) * UNIT).astype(int)
    out = []
    for v in np.diff(whole, axis=0, prepend=0).ravel().tolist():
        v = -2 * v - 1 if v < 0 else 2 * v
        while v >= 32:
            out.append(DIGITS[32 + v % 32])
            v //= 32
        out.append(DIGITS[v])
    return "".join(out)


def unpacked(text: str) -> np.ndarray:
    values, v, shift = [], 0, 0
    for c in text:
        d = DIGITS.index(c)
        v, shift = v + (d % 32 << shift), shift + 5
        if d < 32:
            values.append(-(v + 1) // 2 if v % 2 else v // 2)
            v = shift = 0
    return np.cumsum(np.array(values).reshape(-1, 2), axis=0) / UNIT


@lru_cache(maxsize=None)
def land(country: str) -> shapely.Polygon:
    from mapcreator.regions.border_lines import LINES

    return shapely.Polygon(unpacked("".join(LINES[country].split())))


@lru_cache(maxsize=None)
def gaps(country: str) -> shapely.Geometry:
    """Where in a country its fine heights were never surveyed (`survey_gaps`, by `scripts/make_survey_gaps.py`), to 270 m."""
    from mapcreator.regions.survey_gaps import GAPS

    return shapely.union_all([shapely.make_valid(shapely.Polygon(unpacked("".join(p.split())))) for p in GAPS[country]])
