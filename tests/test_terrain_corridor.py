"""The corridor of ground around a road: no false holes in it, and a real one kept."""

import numpy as np
import shapely

from mapcreator.core import mesh


def test_a_wide_corridor_has_no_false_hole_well_inside_it():
    """GEOS's 700 m buffer of these four points of a street has a 3 m2 hole well within 700 m of them."""
    xy = np.array([[95.4, 54.7], [168.7, 48.4], [169.6, 46.2], [169.5, 43.1]]) + [7600.0, -2200.0]
    plain = shapely.LineString(xy).buffer(700.0, quad_segs=16)
    corridor = mesh._corridor(xy, 700.0)
    assert corridor.is_valid and len(corridor.interiors) == 0
    assert corridor.exterior.equals(plain.exterior)


def test_ground_a_loop_encloses_beyond_the_corridor_stays_out_of_it():
    a = np.radians(np.arange(0.0, 360.0, 2.0))
    corridor = mesh._corridor(1000.0 * np.column_stack([np.cos(a), np.sin(a)]), 700.0)
    assert len(corridor.interiors) == 1
    assert not corridor.contains(shapely.Point(0.0, 0.0))
