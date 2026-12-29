"""NOLA Motorsports Park, Louisiana (OSM way 298904865): the A course.

Nothing found says which way it's driven. The published lap is 4.423 km (Wikipedia); OpenStreetMap's comes to 4.44
km.
"""

FACTS = {
    "name": {"value": "NOLA Motorsports Park", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # On the longest straight. Where on it is our estimate.
    "start_line": {"line": [[-90.2002656, 29.8847146], [-90.2003238, 29.8847892]], "either_way": True,
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "pit_lane": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
