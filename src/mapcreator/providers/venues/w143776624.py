"""East Fortune Race Circuit, East Lothian, Scotland (OSM way 143776624), on an old airfield.

It's built clockwise. OpenStreetMap's lap comes to 2.32 km, and it has the old runway's width, 20 m. No source we may
use gives the published lap or the direction.
"""

FACTS = {
    "name": {"value": "East Fortune Race Circuit", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # On the longest straight, the old runway. No source we may use says where the line is.
    "start_line": {"line": [[-2.7069514, 56.003547], [-2.7068672, 56.0034703]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "pit_lane": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
