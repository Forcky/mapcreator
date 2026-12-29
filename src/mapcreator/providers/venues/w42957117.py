"""Mantorp Park, Sweden (OSM way 42957117, Dragstripen, the drag strip): the long lap.

It's driven clockwise: the order of the names OpenStreetMap gives, from the start straight to the start bend. The
published lap is 3.106 km (Wikipedia); OpenStreetMap's comes to 3.10 km, 15 m wide and 23 m on the drag strip.
"""

FACTS = {
    "name": {"value": "Mantorp Park", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the building OpenStreetMap calls "Dommartorn", the judges' tower.
    "start_line": {"line": [[15.2840269, 58.3692105], [15.2840996, 58.369129]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    # OpenStreetMap calls it "Garage".
    "pit_buildings": [{"way": 327158200, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    "pit_lane": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
