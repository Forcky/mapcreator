"""Atlantic Motorsport Park, Nova Scotia (OSM way 84491757).

OpenStreetMap has it driven clockwise. The published lap is 2.575 km (Wikipedia); OpenStreetMap's comes to 2.40 km.
"""

FACTS = {
    "name": {"value": "Atlantic Motorsport Park", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # On the longest straight. Where on it is our estimate.
    "start_line": {"line": [[-63.4473869, 45.1450378], [-63.4475137, 45.1450298]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "pit_lane": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
