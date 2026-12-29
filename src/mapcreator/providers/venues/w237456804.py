"""Barber Motorsports Park, Alabama (OSM way 237456804).

OpenStreetMap has it driven clockwise. The published lap is 3.830 km (Wikipedia); OpenStreetMap's comes to 3.72 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Barber Motorsports Park", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the building OpenStreetMap calls "Race Control".
    "start_line": {"line": [[-86.6199242, 33.5324659], [-86.619849, 33.5324014]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap's name.
    "pit_lane": {"ways": [237584789], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
