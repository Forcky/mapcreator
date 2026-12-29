"""Circuit Bugatti, Le Mans, France (OSM way 1101935462), the permanent circuit that shares the pits and the Dunlop
curve with the 24 Hours' lap.

OpenStreetMap has it driven clockwise. The published lap is 4.185 km (Wikipedia); OpenStreetMap's comes to 4.16 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Le Mans: Circuit Bugatti", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # OpenStreetMap's start and finish point.
    "start_line": {"line": [[0.2074734, 47.9498733], [0.2076074, 47.9498707]],
                   "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    "width": {"value_m": 12, "source": "Le Repaire des Motards (lerepairedesmotards.com)",
              "licence": "none needed: a fact", "estimated": False},
    # The pits: OpenStreetMap maps the grandstand on their roof, T34, 237 m by 19 m.
    "pit_buildings": [{"way": 482284892, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # OpenStreetMap's names: the way in from the Raccordement, the lane and the way out.
    "pit_lane": {"ways": [257057570, 258179494, 849478718, 354149765, 777192900, 777192901, 257063576], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
