"""Utah Motorsports Campus (OSM way 343796175): the full course, the outer course and the east course.

OpenStreetMap has it driven anticlockwise. The published laps are 7.220, 4.905 and 3.539 km (Wikipedia);
OpenStreetMap's come to 7.20, 4.89 and 3.58 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Utah Motorsports Campus", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the pit lane's buildings. Where on the straight it is is our estimate.
    "start_line": {"line": [[-112.3762675, 40.5831038], [-112.3762685, 40.5831938]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap's name.
    "pit_lane": {"ways": [343798134, 343798136], **OSM},
    # Matched to the published laps by their lengths.
    "layouts": [{"way": 343796175, "key": "full", "name": "Full course", **OSM},
                {"way": 343798138, "key": "outer", "name": "Outer course", **OSM},
                {"way": 343798140, "key": "east", "name": "East course", **OSM}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
