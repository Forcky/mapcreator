"""Sonoma Raceway, California (OSM way 505453048): the long circuit.

OpenStreetMap has it driven clockwise. The published lap is 4.056 km (Wikipedia); OpenStreetMap's comes to 4.05 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Sonoma Raceway", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # The finish and timing line at 38.16152 north, 122.45472 west: on the main straight, past turn 12.
    "start_line": {"line": [[-122.4547593, 38.1614833], [-122.4546882, 38.1615538]],
                   "source": "GT World Challenge America's sector map of 30 March 2023 (gt-world-challenge-america.com)",
                   "licence": "none needed: a fact", "estimated": False},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # It stands along the pit lane, 200 m by 15 m.
    "pit_buildings": [{"way": 1019839490, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # OpenStreetMap's name.
    "pit_lane": {"ways": [230287120], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
