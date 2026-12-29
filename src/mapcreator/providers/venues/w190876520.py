"""Mission Raceway Park, British Columbia (OSM way 190876520): the road course, whose long straight is the drag strip.

OpenStreetMap doesn't say which way it's driven, and it's run both ways (LapMeta). The published lap is 2.2 km
(Wikipedia); OpenStreetMap's comes to 2.20 km.
"""

FACTS = {
    "name": {"value": "Mission Raceway Park", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # On the longest straight. Where on it is our estimate.
    "start_line": {"line": [[-122.3263124, 49.1268636], [-122.3262528, 49.1269447]], "either_way": True,
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "pit_lane": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
