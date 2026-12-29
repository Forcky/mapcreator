"""Falkenbergs Motorbana, Sweden (OSM way 553755364, the start straight): the lap with the chicane.

It's driven clockwise (51gt3.com). The published lap is 1.826 km (a race organiser's notes); OpenStreetMap's comes to
1.84 km.
"""

FACTS = {
    "name": {"value": "Falkenbergs Motorbana", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the long building on the start straight.
    "start_line": {"line": [[12.5657069, 56.9760308], [12.5658028, 56.9759575]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    # The rows' spacing isn't known: it's the grid's usual one.
    "car_grid": {"pole": "right", "source": "The organiser of a race there: pole is on the right",
                 "licence": "none needed: a fact", "estimated": True},
    # It stands beside the start straight, 131 m by 8 m.
    "pit_buildings": [{"way": 553960857, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    "pit_lane": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
