"""Virginia International Raceway (OSM way 91012202): the full course.

OpenStreetMap has it driven clockwise. The published lap is 5.263 km (Wikipedia); OpenStreetMap's comes to 5.26 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Virginia International Raceway", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the long building along the pit lane. Where on the straight it is is our estimate.
    "start_line": {"line": [[-79.2105225, 36.5676227], [-79.2104711, 36.5675427]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # It stands along the pit lane, 90 m by 12 m.
    "pit_buildings": [{"way": 989705687, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # OpenStreetMap's name.
    "pit_lane": {"ways": [20265833], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
