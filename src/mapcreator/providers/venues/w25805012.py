"""Brands Hatch, Kent, England (OSM way 25805012, Brabham Straight): the Grand Prix Circuit, with the Indy Circuit as a
layout.

OpenStreetMap has it driven clockwise. The published laps are 3.916 and 1.944 km (Motorsport UK Yearbook 2023);
OpenStreetMap's come to 3.90 and 1.93 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Brands Hatch", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # OpenStreetMap's start and finish point.
    "start_line": {"line": [[0.260044, 51.360279], [0.260106, 51.3601978]],
                   "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    # OpenStreetMap calls it "Pit Garages".
    "pit_buildings": [{"way": 28767014, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # The ways are matched to the circuits by their lengths.
    "layouts": [{"way": 25805012, "key": "gp", "name": "Grand Prix Circuit", **OSM},
                {"way": 4928103, "key": "indy", "name": "Indy Circuit", **OSM}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
