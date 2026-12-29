"""Chuckwalla Valley Raceway, California (OSM way 218017846).

It's driven both ways round (Wikipedia). The published lap is 4.31 km (Wikipedia); OpenStreetMap's comes to 4.31 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Chuckwalla Valley Raceway", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the pit lane.
    "start_line": {"line": [[-115.3196944, 33.7536682], [-115.3196094, 33.7536126]], "either_way": True,
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap tags it as a pit lane, without a name.
    "pit_lane": {"ways": [218017862], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
