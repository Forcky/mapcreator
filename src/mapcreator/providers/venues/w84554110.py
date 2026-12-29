"""Llandow Circuit, Vale of Glamorgan, Wales (OSM way 84554110), on an old airfield.

OpenStreetMap has it driven clockwise. The published lap is 1.45 km (Motorsport UK Yearbook 2023); OpenStreetMap's
comes to 1.41 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Llandow Circuit", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the pit lane.
    "start_line": {"line": [[-3.496346, 51.4325144], [-3.4963448, 51.4324244]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    # The second is the way out: it leaves the straight for the pit lane and joins it again.
    "pit_lane": {"ways": [893164371, 893164370], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
