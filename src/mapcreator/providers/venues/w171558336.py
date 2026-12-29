"""Goodwood Motor Circuit, West Sussex, England (OSM way 171558336, St Mary's): the lap through the chicane.

OpenStreetMap has it driven clockwise. The published lap is 3.83 km (Motorsport UK Yearbook 2023); OpenStreetMap's
comes to 3.81 km.
"""

FACTS = {
    "name": {"value": "Goodwood Motor Circuit", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # OpenStreetMap's start and finish point.
    "start_line": {"line": [[-0.7525593, 50.8578569], [-0.7527005, 50.8578455]],
                   "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    # OpenStreetMap calls it "The Pits".
    "pit_buildings": [{"way": 216195182, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
