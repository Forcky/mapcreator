"""Blyton Park, Lincolnshire, England (OSM way 129241665): the outer circuit, on an old airfield.

OpenStreetMap has it driven clockwise, and its lap comes to 2.31 km. The published sprint course, which stops short
of the start, is 2.22 km (Motorsport UK, "Motorsport Venues", 2023).
"""

FACTS = {
    "name": {"value": "Blyton Park", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # On the long straight. No source we may use says where the line is.
    "start_line": {"line": [[-0.6955424, 53.4571875], [-0.6954069, 53.4571479]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 9, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "pit_lane": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
