"""Snetterton Circuit, Norfolk, England (OSM way 159636496, Senna Straight): the 300 Circuit, with the 200 Circuit as a
layout.

OpenStreetMap has it driven clockwise. The published laps are 4.78 and 3.19 km (Motorsport UK Yearbook 2023);
OpenStreetMap's come to 4.79 and 3.20 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Snetterton Circuit", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # OpenStreetMap's start and finish point.
    "start_line": {"line": [[0.9448315, 52.4633462], [0.9448193, 52.463436]],
                   "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    # The long building beside the pit lane, 150 m by 13 m.
    "pit_buildings": [{"way": 145755929, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # The ways are matched to the circuits by their lengths.
    "layouts": [{"way": 159636496, "key": "c300", "name": "300 Circuit", **OSM},
                {"way": 161975517, "key": "c200", "name": "200 Circuit", **OSM}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
