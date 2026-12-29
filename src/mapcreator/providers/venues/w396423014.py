"""Cadwell Park, Lincolnshire, England (OSM way 396423014, Park Straight): the Full Circuit, with the Club and Woodland
Circuits as layouts.

OpenStreetMap has it driven clockwise. The published laps are 3.519, 2.375 and 1.367 km (Motorsport UK Yearbook
2023); OpenStreetMap's come to 3.49, 2.38 and 1.37 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Cadwell Park", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the small building at the pit lane's exit, which we take for race control.
    "start_line": {"line": [[-0.0612373, 53.3100991], [-0.0610958, 53.3100687]],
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
