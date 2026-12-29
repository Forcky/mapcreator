"""Circuit des 24 Heures, Le Mans, France (OSM way 1505387934, Route du Golf): the lap of the 24 Hours, from Tertre
Rouge to the Porsche Curves on roads that are public for the rest of the year.

OpenStreetMap has it driven clockwise. The published lap is 13.626 km (the organiser); OpenStreetMap's comes to 13.60
km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Le Mans: 24 Hours' circuit", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # OpenStreetMap's start and finish point: the finish line. It has a start point 145 m further on.
    "start_line": {"line": [[0.2074734, 47.9498733], [0.2076074, 47.9498707]],
                   "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # The pits: OpenStreetMap maps the grandstand on their roof, T34, 237 m by 19 m.
    "pit_buildings": [{"way": 482284892, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # OpenStreetMap's names: the way in, the lane and the way out.
    "pit_lane": {"ways": [258179494, 849478718, 354149765, 777192900, 777192901, 257063576], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
