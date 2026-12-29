"""Canadian Tire Motorsport Park, Ontario (OSM way 1315971775, Mario Andretti Straight), known as Mosport: the Grand
Prix circuit.

OpenStreetMap has it driven clockwise. The published lap is 3.957 km (Wikipedia); OpenStreetMap's comes to 3.94 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Canadian Tire Motorsport Park (Mosport)", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the pit lane.
    "start_line": {"line": [[-78.6730012, 44.0541352], [-78.6730402, 44.0540497]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap calls it "Pit Area": 147 m by 10 m.
    "pit_buildings": [{"way": 661721318, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # OpenStreetMap's name.
    "pit_lane": {"ways": [37059263], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
