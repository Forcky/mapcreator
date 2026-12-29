"""Sebring International Raceway, Florida (OSM way 426154259).

OpenStreetMap has it driven clockwise. The published lap is 6.021 km (Wikipedia); OpenStreetMap's comes to 5.87 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Sebring International Raceway", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the pit garages.
    "start_line": {"line": [[-81.3534303, 27.4502718], [-81.3534297, 27.4501817]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # It stands along the pit lane, 371 m by 10 m.
    "pit_buildings": [{"way": 314729206, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # OpenStreetMap's name.
    "pit_lane": {"ways": [1041888710], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
