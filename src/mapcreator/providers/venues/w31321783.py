"""Sachsenring, Germany (OSM way 31321783).

OpenStreetMap has it driven anticlockwise. The published lap is 3.671 km (Tech3 Racing); OpenStreetMap's comes to
3.65 km.
"""

FACTS = {
    "name": {"value": "Sachsenring", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the building OpenStreetMap calls "Start- und Zieltürme", the start and finish towers (way
    # 34402805).
    "start_line": {"line": [[12.6869351, 50.7913199], [12.687016, 50.7912458]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    # The rows' spacing isn't known: it's the grid's usual one.
    "car_grid": {"pole": "left", "source": "MotoGP's figures for the circuit (Tech3 Racing)",
                 "licence": "none needed: a fact", "estimated": True},
    "width": {"value_m": 12, "source": "MotoGP's figures for the circuit (Tech3 Racing)",
              "licence": "none needed: a fact", "estimated": False},
    # The start and finish towers, 218 m by 15 m, stand along the pit lane.
    "pit_buildings": [{"way": 34402805, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
}
