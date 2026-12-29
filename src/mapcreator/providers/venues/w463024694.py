"""Vancouver Island Motorsport Circuit, British Columbia (OSM way 463024694).

OpenStreetMap doesn't say which way it's driven; it's run clockwise (LapMeta). The published lap is 2.3 km (the
track's operator); OpenStreetMap's comes to 2.32 km.
"""

FACTS = {
    "name": {"value": "Vancouver Island Motorsport Circuit", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # On the longest straight. Where on it is our estimate.
    "start_line": {"line": [[-123.7799194, 48.8024487], [-123.7799003, 48.8023596]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "pit_lane": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
