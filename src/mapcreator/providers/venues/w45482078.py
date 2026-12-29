"""Porsche Ring, Estonia (OSM way 45482078): Audruring, by its older name.

It's driven anticlockwise, and the published lap is 3.170 km (a 2025 race's supplementary regulations);
OpenStreetMap's comes to 3.16 km.
"""

FACTS = {
    "name": {"value": "Porsche Ring", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the pit building.
    "start_line": {"line": [[24.4490637, 58.4018402], [24.4491637, 58.4019133]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 14, "source": "The operator: 12 to 16 m",
              "licence": "none needed: a fact", "estimated": False},
    # It stands beside the main straight, 233 m by 22 m.
    "pit_buildings": [{"way": 320391625, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    "pit_lane": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
