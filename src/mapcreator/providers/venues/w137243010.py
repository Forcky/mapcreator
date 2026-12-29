"""Brainerd International Raceway, Minnesota (OSM way 137243010): the Donnybrooke road course.

OpenStreetMap has it driven clockwise. The published lap is 4.989 km (Wikipedia); OpenStreetMap's comes to 4.80 km.
"""

FACTS = {
    "name": {"value": "Brainerd International Raceway", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # On the longest straight. Where on it is our estimate.
    "start_line": {"line": [[-94.2750247, 46.4196481], [-94.2750886, 46.4195696]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "pit_lane": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
