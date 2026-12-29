"""Gelleråsen Arena, Sweden (OSM way 599046000, the start straight): Karlskoga's race track.

It's driven clockwise, the way OpenStreetMap draws it. The published lap is 2.350 km (Wikipedia); OpenStreetMap's
comes to 2.34 km, 10 m wide.
"""

FACTS = {
    "name": {"value": "Gelleråsen Arena", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the grandstand. Where on the straight it is is our estimate.
    "start_line": {"line": [[14.5161467, 59.3836871], [14.5161671, 59.3835977]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "pit_lane": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
