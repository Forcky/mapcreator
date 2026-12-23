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
    "ripple_strips": [{"place": place, "block_m": block, "line": line, "width_m": STRIP_WIDTH_M[place],
                       "colours": ["blue", "white"], **STRIP_PHOTO} for place, block, line in STRIPS],
}
