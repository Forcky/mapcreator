"""Circuit du Val de Vienne, France (OSM way 41748838).

OpenStreetMap has it driven clockwise. The published lap is 3.768 km (Wikipedia); OpenStreetMap's comes to 3.78 km,
11.4 m wide.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Circuit du Val de Vienne", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the building OpenStreetMap calls "Stands", the pits.
    "start_line": {"line": [[0.6348486, 46.1974377], [0.6348172, 46.1973504]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    # OpenStreetMap calls it "Stands", the pits.
    "pit_buildings": [{"way": 37930571, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # OpenStreetMap calls it "Voie des Stands".
    "pit_lane": {"ways": [37918062], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
