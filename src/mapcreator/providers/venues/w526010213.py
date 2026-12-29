"""Area 27, British Columbia (OSM way 526010213), laid out by Jacques Villeneuve.

OpenStreetMap doesn't say which way it's driven; it's run anticlockwise (LapMeta). The published lap is 4.83 km
(Wikipedia); OpenStreetMap's comes to 4.81 km.
"""

FACTS = {
    "name": {"value": "Area 27 Motorsports Park", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # On the longest straight. Where on it is our estimate.
    "start_line": {"line": [[-119.515618, 49.1615711], [-119.5155456, 49.1614946]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "pit_lane": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
