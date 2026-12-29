"""Circuit Carole, France (OSM way 32693149), the motorcycle circuit north-east of Paris.

OpenStreetMap has it driven clockwise. The published lap is 2.055 km, 9 m wide (Le Repaire des Motards);
OpenStreetMap's comes to 2.07 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Circuit Carole", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the lane along the main straight.
    "start_line": {"line": [[2.5226429, 48.9792848], [2.5227783, 48.9792979]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 9, "source": "Le Repaire des Motards (lerepairedesmotards.com)",
              "licence": "none needed: a fact", "estimated": False},
    # OpenStreetMap doesn't say it's the pit lane: it's the one lane beside the main straight.
    "pit_lane": {"ways": [32693132], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
