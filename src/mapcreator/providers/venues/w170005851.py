"""Knockhill Racing Circuit, Fife, Scotland (OSM way 170005851, Home Straight): the full circuit, with the National
Circuit as a layout.

It's driven clockwise (SMRC, drivers' briefing, 2021). The published laps are 2.09 and 1.82 km (Motorsport UK
Yearbook 2023); OpenStreetMap's come to 2.04 and 1.80 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Knockhill Racing Circuit", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # OpenStreetMap's start and finish point.
    "start_line": {"line": [[-3.5065541, 56.1309502], [-3.5065725, 56.1308608]],
                   "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    # The rows' spacing isn't known: it's the grid's usual one.
    "car_grid": {"pole": "right", "source": "SMRC, drivers' briefing, 2021",
                 "licence": "none needed: a fact", "estimated": True},
    # Mapped as garages, beside the pit lane.
    "pit_buildings": [{"way": 427008427, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # OpenStreetMap names the National Circuit's link.
    "layouts": [{"way": 170005851, "key": "main", "name": "International Circuit", **OSM},
                {"way": 170005874, "key": "national", "name": "National Circuit", **OSM}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
