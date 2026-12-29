"""New Jersey Motorsports Park (OSM way 97404285): Thunderbolt.

It's driven clockwise: lap time tables name the other way "CCW" (lapmeta.com). The published lap is 3.621 km
(Wikipedia); OpenStreetMap's comes to 3.49 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "New Jersey Motorsports Park: Thunderbolt", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the pit lane.
    "start_line": {"line": [[-75.0742023, 39.3609839], [-75.0741429, 39.3610613]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap's name.
    "pit_lane": {"ways": [97510526], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
