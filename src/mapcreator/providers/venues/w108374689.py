"""Anglesey Circuit (Trac Môn), Wales (OSM way 108374689): the International Circuit, with the Coastal Circuit as a
layout.

OpenStreetMap has it driven clockwise. The published laps are 3.38 and 2.49 km (Motorsport UK Yearbook 2023);
OpenStreetMap's come to 3.29 and 2.47 km. The Club Circuit joins the pit straight beside the start line, too late for
a grid.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Anglesey Circuit", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the garages, on the pit straight.
    "start_line": {"line": [[-4.4956956, 53.1885459], [-4.4956634, 53.1884579]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    # The rows' spacing isn't known: it's the grid's usual one.
    "car_grid": {"pole": "left", "source": "BRSCC, drivers' briefing, 2021",
                 "licence": "none needed: a fact", "estimated": True},
    "width": {"value_m": 12.0, "source": "OpenStreetMap: the gap between the grass it maps either side",
              "licence": "none needed: a fact", "estimated": True},
    # The two long buildings beside race control.
    "pit_buildings": [{"way": 1234485402, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True},
                      {"way": 1234485401, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # The cars' own lane. OpenStreetMap has the National Circuit's pits too, on the other side of the paddock.
    "pit_lane": {"ways": [264840723], **OSM},
    # The ways are matched to the circuits by their lengths.
    "layouts": [{"way": 108374689, "key": "intl", "name": "International Circuit", **OSM},
                {"way": 108374690, "key": "coastal", "name": "Coastal Circuit", **OSM}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
