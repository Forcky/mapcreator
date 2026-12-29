"""Summit Point Motorsports Park, West Virginia (OSM way 572443699): the main circuit.

OpenStreetMap has it driven clockwise. The published lap is 3.219 km (Wikipedia); OpenStreetMap's comes to 3.22 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Summit Point: main circuit", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the pit lane.
    "start_line": {"line": [[-77.9677973, 39.2379669], [-77.9679069, 39.2379964]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap's name.
    "pit_lane": {"ways": [572443703], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
