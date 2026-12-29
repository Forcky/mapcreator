"""Willow Springs International Raceway, California (OSM way 10440074): Big Willow, the 2.5 mile road course.

It's driven clockwise: that way round, it begins with a square left-hander and ends with two right-handers, as the
operator describes it. The published lap is 4.023 km (Wikipedia); OpenStreetMap's comes to 3.94 km.
"""

FACTS = {
    "name": {"value": "Willow Springs: Big Willow", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # On the longest straight. Where on it is our estimate.
    "start_line": {"line": [[-118.2627868, 34.8709664], [-118.2627258, 34.8710411]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "pit_lane": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
