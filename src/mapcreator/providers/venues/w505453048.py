"""Sonoma Raceway, California (OSM way 505453048): the long circuit.

OpenStreetMap has it driven clockwise. The published lap is 4.056 km (Wikipedia); OpenStreetMap's comes to 4.05 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Sonoma Raceway", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the long building along the pit lane. Where on the straight it is is our estimate.
    "start_line": {"line": [[-122.4520003, 38.1594144], [-122.4521101, 38.1593895]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # It stands along the pit lane, 200 m by 15 m.
    "pit_buildings": [{"way": 1019839490, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # OpenStreetMap's name.
    "pit_lane": {"ways": [230287120], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
