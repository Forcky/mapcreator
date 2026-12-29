"""Circuit Goodyear, Colmar-Berg, Luxembourg (OSM way 82985183): a tyre maker's test track that cars have raced on.

The published lap is 4.035 km (Wikipedia); OpenStreetMap's comes to 4.02 km. We found no good source for which way
it's raced.
"""

FACTS = {
    "name": {"value": "Circuit Goodyear", "source": "Wikipedia", "licence": "none needed: a fact",
             "estimated": False},
    # On the longest straight.
    "start_line": {"line": [[6.1039369, 49.7959091], [6.1038036, 49.795935]], "either_way": True,
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "pit_lane": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
