"""Circuito Internacional de Vila Real, Portugal (OSM way 36782547, Rua Gaspar Sameiro): the street circuit, as it's
been since 2014.

OpenStreetMap has it driven clockwise. The published lap is 4.785 km (Wikipedia); OpenStreetMap's comes to 4.75 km,
12 m wide on most of the roads outside the town. The joker lap isn't in it.
"""

FACTS = {
    "name": {"value": "Circuito Internacional de Vila Real", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # The finish straight is on Avenida da Europa (SAPO 24). Where on it is our estimate.
    "start_line": {"line": [[-7.732342, 41.2978874], [-7.7322233, 41.2978982]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 9, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "pit_lane": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
