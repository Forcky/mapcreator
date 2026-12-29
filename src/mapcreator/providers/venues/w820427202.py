"""Oulton Park, Cheshire, England (OSM way 820427202, Hilltop): the International Circuit, with the Island and Fosters
Circuits as layouts.

OpenStreetMap has it driven clockwise. The published laps are 4.33, 3.64 and 2.67 km (Motorsport UK Yearbook 2023);
OpenStreetMap's come to 4.32, 3.57 and 2.68 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Oulton Park", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # OpenStreetMap's start and finish point.
    "start_line": {"line": [[-2.6127335, 53.1800267], [-2.6128805, 53.1800093]],
                   "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    # The long building beside the pit lane, 147 m by 11 m.
    "pit_buildings": [{"way": 721714388, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # The ways are matched to the circuits by OpenStreetMap's names for the corners and by their lengths.
    "layouts": [{"way": 820427202, "key": "intl", "name": "International Circuit", **OSM},
                {"ways": [27299255, 820427876], "key": "island", "name": "Island Circuit", **OSM},
                {"way": 29187915, "key": "fosters", "name": "Fosters Circuit", **OSM}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
