"""Circuit d'Albi, France (OSM way 95802415).

OpenStreetMap has it driven clockwise. The published lap is 3.565 km (Wikipedia); OpenStreetMap's comes to 3.57 km,
11 m wide.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Circuit d'Albi", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the row of buildings along the pit lane.
    "start_line": {"line": [[2.1185814, 43.9161785], [2.1185154, 43.9161022]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    # They stand along the pit lane, 85 m by 9 m and 83 m by 5 m.
    "pit_buildings": [{"way": 68193905, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True},
                      {"way": 68194558, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # OpenStreetMap's name.
    "pit_lane": {"ways": [95850493], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
