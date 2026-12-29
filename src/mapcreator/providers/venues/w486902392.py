"""RAD Torque Raceway, Alberta (OSM way 486902392), which was Castrol Raceway: the road course.

OpenStreetMap has it driven clockwise. The published lap is 2.7 km (LapMeta); OpenStreetMap's comes to 2.69 km.
"""

FACTS = {
    "name": {"value": "RAD Torque Raceway", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # On the longest straight. Where on it is our estimate.
    "start_line": {"line": [[-113.5923773, 53.3310672], [-113.5925103, 53.3311094]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "pit_lane": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
