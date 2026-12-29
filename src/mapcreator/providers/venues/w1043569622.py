"""Circuit ICAR, Quebec (OSM way 1043569622), on the runways of Mirabel's old airport.

OpenStreetMap has it driven anticlockwise. The published lap is 3.420 km (Wikipedia); OpenStreetMap's comes to 3.33
km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Circuit ICAR", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the pit lane.
    "start_line": {"line": [[-74.0262021, 45.6829633], [-74.0262905, 45.6830287]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap's name.
    "pit_lane": {"ways": [1216833928], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
