"""Circuit Mont-Tremblant, Quebec (OSM way 176774725): the full course, with the chicane and the North course as
layouts.

OpenStreetMap has it driven clockwise. The published full lap is 4.218 km and the North course 2.460 (Wikipedia);
OpenStreetMap's come to 4.23 and 2.47 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Circuit Mont-Tremblant", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the pit lane.
    "start_line": {"line": [[-74.6112846, 46.1934529], [-74.6112194, 46.1933751]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap's name.
    "pit_lane": {"ways": [446679157], **OSM},
    # OpenStreetMap calls one "Chicane". The North course's name is the track's operator's.
    "layouts": [{"way": 176774725, "key": "full", "name": "Full course", **OSM},
                {"way": 562614187, "key": "chicane", "name": "By the chicane", **OSM},
                {"way": 176774734, "key": "north", "name": "North course", **OSM}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
