"""Achna Speedway, Cyprus (OSM way 734690065): the long lap.

It's driven clockwise, 1.97 km round (lapmeta.com); OpenStreetMap's comes to 1.98 km. The way starts with a straight
that the lap crosses three times and doesn't use.
"""

FACTS = {
    "name": {"value": "Achna Speedway", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # On the longest straight.
    "start_line": {"line": [[33.7999981, 35.0240708], [33.8000599, 35.0241452]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "pit_lane": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
