"""Circuit de Charade, France (OSM way 34405294): the circuit of today, half as long as the one Formula One drove.

OpenStreetMap has it driven clockwise. The published lap is 3.975 km (Wikipedia); OpenStreetMap's comes to 3.94 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Circuit de Charade", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the grandstand.
    "start_line": {"line": [[3.0274197, 45.7409402], [3.0274821, 45.7408614]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    # OpenStreetMap has them as garages, in a row along the pit lane.
    "pit_buildings": [{"way": 62942090, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True},
                      {"way": 62944834, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True},
                      {"way": 62944052, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # OpenStreetMap's name.
    "pit_lane": {"ways": [37073610], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
