"""Baskerville Raceway, Tasmania (OSM way 139014945)."""

PHOTO = {"source": "Measured on theLIST AerialPhoto2024, checked against 2020 and 2022", "licence": "CC BY 3.0 AU",
         "estimated": False}

# The ripple strips, as traced in the direction the track is driven: which side of the corner, the length of a painted
# block, and the strip's line. How high they are isn't known (`core.race.ripple_strips` estimates it).
STRIPS = [
    ("inside", 1.7, [
        [147.2958760, -42.7453416], [147.2959446, -42.7452985], [147.2960251, -42.7452648],
        [147.2961089, -42.7452444], [147.2961975, -42.7452438]]),
    ("outside", 0.95, [
        [147.2961242, -42.7451523], [147.2962335, -42.7451563], [147.2963404, -42.7451700],
        [147.2964393, -42.7451920], [147.2965336, -42.7452167], [147.2966270, -42.7452411],
        [147.2967204, -42.7452656], [147.2968138, -42.7452900], [147.2969077, -42.7453146],
        [147.2970026, -42.7453424]]),
    ("inside", 1.7, [
        [147.2973043, -42.7455722], [147.2973606, -42.7456216], [147.2974020, -42.7456793],
        [147.2974291, -42.7457420], [147.2974411, -42.7458057], [147.2974338, -42.7458688],
        [147.2974080, -42.7459288], [147.2973642, -42.7459769], [147.2972998, -42.7460140],
        [147.2972209, -42.7460397], [147.2971328, -42.7460521]]),
    ("outside", 0.95, [
        [147.2974355, -42.7455453], [147.2974950, -42.7456132], [147.2975365, -42.7456869],
        [147.2975605, -42.7457645], [147.2975631, -42.7458462], [147.2975415, -42.7459263]]),
    ("inside", 3.4, [
        [147.2967197, -42.7461799], [147.2966196, -42.7462290], [147.2965471, -42.7462990]]),
    ("outside", 0.95, [
        [147.2963903, -42.7463507], [147.2963729, -42.7464353], [147.2963696, -42.7465172],
        [147.2963726, -42.7465978], [147.2963777, -42.7466764], [147.2963840, -42.7467551],
        [147.2963906, -42.7468343], [147.2964013, -42.7469162]]),
    ("inside", 1.7, [
        [147.2965652, -42.7469969], [147.2966065, -42.7470369], [147.2966549, -42.7470603]]),
    ("outside", 0.95, [
        [147.2964588, -42.7470412], [147.2965376, -42.7471138], [147.2966534, -42.7471544],
        [147.2967648, -42.7471669], [147.2968710, -42.7471738], [147.2969808, -42.7471736],
        [147.2970895, -42.7471688], [147.2971967, -42.7471562], [147.2973033, -42.7471366]]),
    ("inside", 3.4, [
        [147.2995865, -42.7457351], [147.2996288, -42.7456602], [147.2996391, -42.7455830]]),
    ("outside", 0.95, [
        [147.2997587, -42.7455522], [147.2997420, -42.7454694], [147.2997080, -42.7453881],
        [147.2996626, -42.7453141], [147.2996125, -42.7452442], [147.2995586, -42.7451766],
        [147.2995021, -42.7451086], [147.2994426, -42.7450440], [147.2993835, -42.7449800],
        [147.2993244, -42.7449159], [147.2992649, -42.7448515]]),
    ("inside", 3.4, [
        [147.2979935, -42.7438751], [147.2979139, -42.7438603], [147.2978321, -42.7438543]]),
    ("outside", 0.95, [
        [147.2975855, -42.7438001], [147.2974901, -42.7438311], [147.2973948, -42.7438706],
        [147.2973112, -42.7439116], [147.2972276, -42.7439526], [147.2971439, -42.7439936],
        [147.2970603, -42.7440347], [147.2969766, -42.7440757], [147.2968930, -42.7441167],
        [147.2968094, -42.7441577]]),
    ("inside", 2.1, [
        [147.2921004, -42.7466681], [147.2920850, -42.7467596], [147.2921017, -42.7468467]]),
]
STRIP_PHOTO = {"source": "Traced on theLIST AerialPhoto2024", "licence": "CC BY 3.0 AU", "estimated": False}
STRIP_WIDTH_M = {"inside": 1.0, "outside": 1.1}  # within 0.2 m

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
    # A mast on the pit wall 29 m past the line, with a head on it and one on an arm out over the track. Its shadow shows
    # both in the 2022 and 2024 photos. How high they are can't be measured there: `core.race.start_lights` has a rule.
    "start_lights": {"at": [147.2948755, -42.7462245], "arm_m": 1.7, **PHOTO},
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
    "ripple_strips": [{"place": place, "block_m": block, "line": line, "width_m": STRIP_WIDTH_M[place],
                       "colours": ["blue", "white"], **STRIP_PHOTO} for place, block, line in STRIPS],
    # The bridge over the track and the pit lane, whose stairs OSM doesn't map: at the pit side they turn to run beside
    # the pit lane. Its height isn't known.
    "footbridges": [{"way": 1030896559, "colour": "dark",
                     "stairs": [{"end": "start", "lonlat": [[147.2956348, -42.7456337], [147.2956913, -42.7456779]]},
                                {"end": "end", "lonlat": [[147.2953859, -42.7455064], [147.2953069, -42.7455803]]}],
                     **PHOTO}],
}
