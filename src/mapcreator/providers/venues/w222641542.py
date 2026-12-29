"""Croft Circuit, North Yorkshire, England (OSM way 222641542, Back Straight).

OpenStreetMap has it driven clockwise. The published lap is 3.38 km (Motorsport UK Yearbook 2023); OpenStreetMap's
comes to 3.29 km.
"""

FACTS = {
    "name": {"value": "Croft Circuit", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # OpenStreetMap's start and finish point.
    "start_line": {"line": [[-1.5556271, 54.4553995], [-1.5554779, 54.4553761]],
                   "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    # The rows' spacing isn't known: it's the grid's usual one.
    "car_grid": {"pole": "right", "source": "750 Motor Club, drivers' briefing, 2021",
                 "licence": "none needed: a fact", "estimated": True},
    # The long building beside the pit lane, 123 m by 10 m.
    "pit_buildings": [{"way": 108148281, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
