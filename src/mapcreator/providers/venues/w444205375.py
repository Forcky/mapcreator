"""Mid-Ohio Sports Car Course (OSM way 444205375).

OpenStreetMap has it driven clockwise. The published lap is 3.634 km (Wikipedia); OpenStreetMap's comes to 3.64 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Mid-Ohio Sports Car Course", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the tower by the pit lane.
    "start_line": {"line": [[-82.6353998, 40.6894448], [-82.6353942, 40.6895347]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # They stand along the pit lane, 41 to 70 m long.
    "pit_buildings": [{"way": 1315208900, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True},
                      {"way": 1315208902, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True},
                      {"way": 1315208901, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # OpenStreetMap's name.
    "pit_lane": {"ways": [444205379], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
