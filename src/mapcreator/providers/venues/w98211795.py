"""Gimli Motorsports Park, Manitoba (OSM way 98211795): the road course, on an old airfield.

OpenStreetMap doesn't say which way it's driven; it's run anticlockwise (LapMeta). The published lap is 2.14 km
(LapMeta); OpenStreetMap's comes to 2.15 km.
"""

FACTS = {
    "name": {"value": "Gimli Motorsports Park", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # On the longest straight. Where on it is our estimate.
    "start_line": {"line": [[-97.0502042, 50.6275295], [-97.0500986, 50.6274695]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "pit_lane": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
