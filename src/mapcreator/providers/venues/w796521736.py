"""GingerMan Raceway, Michigan (OSM way 796521736): the lap since 2010, with the first one as a layout.

OpenStreetMap has it driven clockwise. The published laps are 2.14 miles, 3.44 km, and 1.88 miles, 3.03 km (the
track); OpenStreetMap's come to 3.44 and 3.03 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "GingerMan Raceway", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the small building on the first straight. Where on it is our estimate.
    "start_line": {"line": [[-86.1405344, 42.4080393], [-86.1404128, 42.4080401]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 11, "source": "The track's own page: 36 feet",
              "licence": "none needed: a fact", "estimated": False},
    # OpenStreetMap doesn't say this is the pit lane: it leaves the last bend and runs along the first straight.
    "pit_lane": {"ways": [42851179, 796521714, 796521715], **OSM},
    # Matched by their lengths.
    "layouts": [{"way": 628543900, "key": "long", "name": "Since 2010", **OSM},
                {"way": 796521735, "key": "short", "name": "Before 2010", **OSM}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
