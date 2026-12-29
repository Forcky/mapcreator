"""Circuit Pau-Arnos, France (OSM way 61498515).

It's driven clockwise, and the published lap is 3.030 km, 11 m wide (Le Repaire des Motards); OpenStreetMap's comes
to 2.98 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Circuit Pau-Arnos", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the buildings along the lane next to the main straight.
    "start_line": {"line": [[-0.5321135, 43.4464893], [-0.5322242, 43.4464491]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 11, "source": "Le Repaire des Motards (lerepairedesmotards.com)",
              "licence": "none needed: a fact", "estimated": False},
    # They stand along the pit lane, 63 and 85 m long.
    "pit_buildings": [{"way": 1184003808, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True},
                      {"way": 1184003807, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # OpenStreetMap doesn't say it's the pit lane: it runs beside the main straight and past the buildings.
    "pit_lane": {"ways": [61498517], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
