"""Pacific Raceways, Washington (OSM way 120256339).

OpenStreetMap has it driven anticlockwise. The published lap is 3.621 km (Wikipedia); OpenStreetMap's comes to 3.62
km.
"""

FACTS = {
    "name": {"value": "Pacific Raceways", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # On the longest straight, past the grandstands. Where on it is our estimate.
    "start_line": {"line": [[-122.1408846, 47.320694], [-122.1408708, 47.3207835]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "pit_lane": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
