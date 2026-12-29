"""Circuit Gilles Villeneuve, Montreal (OSM way 136717490), on Notre Dame Island.

OpenStreetMap has it driven clockwise. The published lap is 4.361 km (Wikipedia); OpenStreetMap's comes to 4.36 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Circuit Gilles Villeneuve", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the pit lane.
    "start_line": {"line": [[-73.5227429, 45.500414], [-73.5228683, 45.5003954]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap doesn't name it: a one-way road beside the start straight, from the last corner to the second.
    "pit_lane": {"ways": [413000959], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
