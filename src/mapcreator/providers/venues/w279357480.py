"""Calabogie Motorsports Park, Ontario (OSM way 279357480): the full course, with the East course as a layout.

OpenStreetMap has it driven clockwise. The published laps are 5.050 and 2.810 km (Wikipedia); OpenStreetMap's come to
4.99 and 2.75 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Calabogie Motorsports Park", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the pit lane.
    "start_line": {"line": [[-76.6698384, 45.3016383], [-76.6698286, 45.3017281]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap's name.
    "pit_lane": {"ways": [432772459], **OSM},
    # The names are the track's operator's.
    "layouts": [{"way": 279357480, "key": "full", "name": "Full course", **OSM},
                {"way": 432772457, "key": "east", "name": "East course", **OSM}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
