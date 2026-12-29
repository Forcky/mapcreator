"""Circuit de Croix-en-Ternois, France (OSM way 59322352).

OpenStreetMap has it driven clockwise. The published lap is 1.9 km, 9 m wide (Le Repaire des Motards);
OpenStreetMap's comes to 1.81 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Circuit de Croix-en-Ternois", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the lane along the main straight.
    "start_line": {"line": [[2.2957335, 50.3788514], [2.2957905, 50.3787691]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 9, "source": "Le Repaire des Motards (lerepairedesmotards.com)",
              "licence": "none needed: a fact", "estimated": False},
    # OpenStreetMap calls it "Sortie", the way out: it's the only lane beside the main straight.
    "pit_lane": {"ways": [844535569], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
