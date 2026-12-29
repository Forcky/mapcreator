"""Mallory Park, Leicestershire, England (OSM way 215336384, Gerard's Bend): the full circuit without its chicanes, as
cars race it (750 Motor Club, drivers' briefing, 2020), with the Oval as a layout.

OpenStreetMap has it driven clockwise. The published laps are 2.17 and 1.61 km (Motorsport UK Yearbook 2023);
OpenStreetMap's come to 2.03 and 1.55 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Mallory Park", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # OpenStreetMap's start and finish point.
    "start_line": {"line": [[-1.3369, 52.5986614], [-1.3370478, 52.598659]],
                   "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    # The rows are closer than usual, so that all of them stand where both laps have come together.
    "car_grid": {"row_pitch_m": 9.0, "pole": "right", "source": "Our estimate",
                 "licence": "none needed: a fact", "estimated": True},
    # The ways are matched to the circuits by their lengths.
    "layouts": [{"way": 215336384, "key": "full", "name": "Full Circuit", **OSM},
                {"way": 215336596, "key": "oval", "name": "Oval Circuit", **OSM}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
