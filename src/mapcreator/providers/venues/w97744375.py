"""Rockingham Motor Speedway, Corby, England (OSM way 97744375): the banked oval, with the International Super Sports
Car Circuit through the infield as a layout. It closed to racing in November 2018, and much of the site stores cars
now.

OpenStreetMap has it driven anticlockwise. The published laps are 2.38 and 3.12 km (Wikipedia), and so are
OpenStreetMap's.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Rockingham Motor Speedway", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the long pit building, on the straight that runs past it.
    "start_line": {"line": [[-0.6623188, 52.5148268], [-0.6624584, 52.5147976]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 18.3, "source": "Wikipedia, Rockingham Motor Speedway: the oval is 60 ft wide",
              "licence": "none needed: a fact", "estimated": True},
    # The long building beside the pit lane, 237 m by 12 m.
    "pit_buildings": [{"way": 426326883, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # The ways are matched to the circuits by their lengths.
    "layouts": [{"way": 97744375, "key": "oval", "name": "Oval", **OSM},
                {"way": 238299194, "key": "issc", "name": "International Super Sports Car Circuit", **OSM}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
