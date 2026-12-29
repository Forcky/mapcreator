"""Pembrey Circuit, Carmarthenshire, Wales (OSM way 1546857194, Speedway Straight): the National Circuit.

OpenStreetMap has it driven clockwise. The published lap is 2.343 km (Motorsport UK Yearbook 2023); OpenStreetMap's
comes to 2.33 km.
"""

FACTS = {
    "name": {"value": "Pembrey Circuit", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # OpenStreetMap's start and finish point.
    "start_line": {"line": [[-4.3239309, 51.7059049], [-4.3238053, 51.7058601]],
                   "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    # The two long buildings beside the pit lane.
    "pit_buildings": [{"way": 1546857272, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True},
                      {"way": 999853082, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
