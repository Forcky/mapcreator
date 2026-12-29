"""Circuit de Lédenon, France (OSM way 43165485).

It's driven anticlockwise, and the published lap is 3.151 km (Wikipedia); OpenStreetMap's comes to 3.15 km. It's 9 to
12 m wide (Le Repaire des Motards).
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Circuit de Lédenon", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the building along the pit lane.
    "start_line": {"line": [[4.5046305, 43.9245617], [4.5045083, 43.9245797]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 10.5, "source": "Le Repaire des Motards (lerepairedesmotards.com): 9 to 12 m",
              "licence": "none needed: a fact", "estimated": True},
    # It stands along the pit lane, 167 m by 12 m.
    "pit_buildings": [{"way": 1184829603, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # OpenStreetMap doesn't say it's the pit lane: it leaves the last straight and runs behind the wall past the pits.
    "pit_lane": {"ways": [494787261], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
