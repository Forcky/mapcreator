"""Baskerville Raceway, Tasmania (OSM way 139014945)."""

PHOTO = {"source": "Measured on theLIST AerialPhoto2024, checked against 2020 and 2022", "licence": "CC BY 3.0 AU",
         "estimated": False}

FACTS = {
    "name": {"value": "Baskerville Raceway", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Kerb to kerb, edge lines included: 10.1 m at the start line, 9.9 m half way down the straight.
    "width": {"value_m": 10.0, **PHOTO},
    # Across the road, from its left edge to its right.
    "start_line": {"lonlat": [[147.2946816, -42.7464408], [147.2947849, -42.7464914]], "width_m": 0.3, **PHOTO},
    # Two cars abreast, no stagger. The front row's boxes start 0.7 m behind the line.
    "car_grid": {"rows": 13, "row_pitch_m": 15.93, "column_gap_m": 5.1, "front_behind_line_m": 0.7, "pole": "right",
                 "source": "Measured on theLIST AerialPhoto2024; pole from the supplementary regulations of the 2026 "
                           "Tasmanian Circuit Racing Championship, round 1",
                 "licence": "CC BY 3.0 AU", "estimated": False},
    # Where the painted edge line stops for the pit entry and exit.
    "edge_gaps": [{"lonlat": [[147.2926695, -42.7471696], [147.292823, -42.7472003]], "note": "pit entry", **PHOTO},
                  {"lonlat": [[147.2955393, -42.7455077], [147.2957682, -42.7452979]], "note": "pit exit", **PHOTO}],
    # The ways OSM maps as driveways: the pit entry, off the inside of the last corner, then the pit lane.
    "pit_lane": {"ways": [1030896542, 1030896556], **PHOTO},
    # The one trap, outside the bend 745 m along OSM's line: its edge found by colour, then checked by eye.
    "gravel_traps": [{"outline": [[147.299513, -42.745003], [147.299517, -42.745015], [147.299627, -42.7451],
                                  [147.299861, -42.745358], [147.299943, -42.745521], [147.299985, -42.745659],
                                  [147.300009, -42.74568], [147.300038, -42.745662], [147.300051, -42.745639],
                                  [147.300212, -42.745527], [147.3002, -42.745479], [147.300142, -42.74538],
                                  [147.299922, -42.745205], [147.299876, -42.745152], [147.299619, -42.744955],
                                  [147.29959, -42.744961], [147.299578, -42.744955], [147.299513, -42.745003]],
                      "source": "Traced on theLIST AerialPhoto2024 (built since the 2022 photo)",
                      "licence": "CC BY 3.0 AU", "estimated": False}],
}
