"""New Jersey Motorsports Park (OSM way 97404293): Lightning.

Nothing found settles which way it's driven. The published lap is 3.058 km (Wikipedia); OpenStreetMap's comes to 2.99
km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "New Jersey Motorsports Park: Lightning", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the pit lane.
    "start_line": {"line": [[-75.0543498, 39.3611418], [-75.0542556, 39.3610891]], "either_way": True,
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap's name.
    "pit_lane": {"ways": [97510517], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
