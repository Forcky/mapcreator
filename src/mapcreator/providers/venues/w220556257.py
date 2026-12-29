"""Summit Point Motorsports Park, West Virginia (OSM way 220556257): the Shenandoah circuit, which has a copy of the
Nordschleife's Karussell.

OpenStreetMap has it driven anticlockwise. The published lap is 3.540 km (Wikipedia); OpenStreetMap's comes to 3.37
km.
"""

FACTS = {
    "name": {"value": "Summit Point: Shenandoah circuit", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # On the longest straight. Where on it is our estimate.
    "start_line": {"line": [[-77.9817584, 39.2403309], [-77.9818662, 39.2403641]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "pit_lane": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
