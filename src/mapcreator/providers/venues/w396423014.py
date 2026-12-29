"""Cadwell Park, Lincolnshire, England (OSM way 396423014, Park Straight): the Full Circuit, with the Club and Woodland
Circuits as layouts.

OpenStreetMap has it driven clockwise. The published laps are 3.519, 2.375 and 1.367 km (Motorsport UK Yearbook
2023); OpenStreetMap's come to 3.49, 2.38 and 1.37 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Cadwell Park", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # On the straight before Coppice, past where the Club Circuit joins it and before the Woodland Circuit leaves it,
    # so all three laps pass it. No source we may use says where along it.
    "start_line": {"line": [[-0.0606193, 53.308337], [-0.0607633, 53.308363]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    # The rows' spacing isn't known: it's the grid's usual one.
    "car_grid": {"pole": "left", "source": "SMRC, drivers' briefing, 2021",
                 "licence": "none needed: a fact", "estimated": True},
    # The ways are matched to the circuits by their lengths.
    "layouts": [{"way": 396423014, "key": "full", "name": "Full Circuit", **OSM},
                {"way": 117987847, "key": "club", "name": "Club Circuit", **OSM},
                {"way": 396424044, "key": "woodland", "name": "Woodland Circuit", **OSM}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
