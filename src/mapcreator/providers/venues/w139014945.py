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
    # Small brackets for motorcycles, painted over the cars' boxes: nine rows of three, + = left of the road's middle.
    "motorcycle_grid": {"behind_line_m": [0.8, 10.0, 16.8, 26.0, 32.8, 42.0, 48.8, 58.0, 64.8],
                        "offsets_m": [[3.7, 0.8, -2.2], [2.3, -0.6, -3.5]], "step_back_m": 2.15, **PHOTO},
    # Two small upright objects with shadows, 49 m apart on the right before the last corner. The photos don't show what
    # they say: the numbers are our reading.
    "brake_boards": [{"at": [147.2929878, -42.746013], "text": "100", **PHOTO, "estimated": True},
                     {"at": [147.2924941, -42.7462562], "text": "50", **PHOTO, "estimated": True}],
    # Where the painted edge line stops for the pit entry and exit.
    "edge_gaps": [{"lonlat": [[147.2926695, -42.7471696], [147.292823, -42.7472003]], "note": "pit entry", **PHOTO},
                  {"lonlat": [[147.2955393, -42.7455077], [147.2957682, -42.7452979]], "note": "pit exit", **PHOTO}],
    # The ways OSM maps as driveways: the pit entry, off the inside of the last corner, then the pit lane.
    "pit_lane": {"ways": [1030896542, 1030896556], **PHOTO},
    # The low wall between the straight and the pit lane, in driving order, and the lane's sealed edge on its other side.
    "pit_wall": {"lonlat": [[147.2945544, -42.7465798], [147.2948228, -42.7462789], [147.2950963, -42.7459855],
                            [147.2954001, -42.7456395], [147.2954609, -42.7455756]], **PHOTO},
    "pit_lane_outer_edge": {"lonlat": [[147.2945890, -42.7463621], [147.2947207, -42.7462191], [147.2948726, -42.7460536],
                            [147.2950347, -42.7458731], [147.2951765, -42.7457302], [147.2952981, -42.7456023]], **PHOTO},
    # The pit lane's painted lines: its edge on the garages' side, then the pair that part the fast lane from the working
    # lane, about 0.9 m apart, each broken where the seal has been patched. The two white lines nearer the track have
    # posts and are rails, not paint.
    "pit_lines": [{"lonlat": xy, "width_m": 0.1, **PHOTO} for xy in (
        [[147.2945903, -42.7463641], [147.2947807, -42.7461604], [147.295006, -42.7459199], [147.295299, -42.7456066]],
        [[147.2947152, -42.7463012], [147.2948536, -42.746153], [147.2949468, -42.7460529], [147.2950547, -42.7459384]],
        [[147.2950771, -42.7459137], [147.2952227, -42.7457561], [147.2953453, -42.7456245]],
        [[147.2947243, -42.7463057], [147.2948617, -42.746157], [147.294956, -42.7460574], [147.29507, -42.7459361]],
        [[147.2950917, -42.7459122], [147.2952318, -42.7457606], [147.295375, -42.7456072]])],
    # The control tower by the start line, which OSM maps as a plain building. How many storeys it has isn't known.
    "pit_buildings": [{"way": 1030896548, "kind": "tower", **PHOTO}],
}
