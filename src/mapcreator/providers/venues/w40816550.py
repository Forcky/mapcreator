"""Anneau du Rhin, France (OSM way 40816550): the lap with the western loop.

OpenStreetMap has it driven clockwise. The operator gives this circuit as 3.7 km and 10 to 12 m wide; OpenStreetMap's
comes to 3.48 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Anneau du Rhin", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the building OpenStreetMap calls "Stands Voitures", the cars' pits.
    "start_line": {"line": [[7.4144762, 47.951827], [7.4144177, 47.9517459]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 11, "source": "The operator: 10 to 12 m",
              "licence": "none needed: a fact", "estimated": False},
    # OpenStreetMap calls it "Stands Voitures", the cars' pits.
    "pit_buildings": [{"way": 507009823, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # OpenStreetMap calls it "Sortie Stands", the way out of the pits.
    "pit_lane": {"ways": [507009822], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
