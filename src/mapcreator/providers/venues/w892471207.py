"""Thruxton Circuit, Hampshire, England (OSM way 892471207, Goodwood).

OpenStreetMap has it driven clockwise. The published lap is 3.79 km (Motorsport UK Yearbook 2023); OpenStreetMap's
comes to 3.77 km.
"""

FACTS = {
    "name": {"value": "Thruxton Circuit", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # OpenStreetMap's start and finish point.
    "start_line": {"line": [[-1.6090597, 51.2076426], [-1.6089331, 51.207685]],
                   "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    "width": {"value_m": 12.5, "source": "OpenStreetMap: the gap between the grass it maps either side",
              "licence": "none needed: a fact", "estimated": True},
    # OpenStreetMap calls it "Pits".
    "pit_buildings": [{"way": 168913428, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
