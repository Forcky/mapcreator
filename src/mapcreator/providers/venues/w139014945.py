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
TRACED = {"source": "Traced by eye on theLIST AerialPhoto2024", "licence": "CC BY 3.0 AU", "estimated": False}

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
    # Its seven white huts, a couple of metres square. No sign can be read: the numbers count them from the start line,
    # which fits the Hobart Sporting Car Club's Regularity Enduro manual (v7.2, 2025 draft): point 4 is at Skyline and
    # 5 at Calvins, the start of the main straight.
    "marshal_posts": [{"number": n, "at": at, **PHOTO} for n, at in (
        ("1", [147.295748, -42.745532]),
        ("2", [147.297375, -42.745778]),
        ("3", [147.296616, -42.746913]),
        ("4", [147.299369, -42.745862]),
        ("5", [147.298009, -42.743945]),
        ("6", [147.295515, -42.744971]),
        ("7", [147.292556, -42.746524]),
    )],
    # Named by that manual at flag points 4 and 5, so they're the corners those huts stand at.
    "corner_names": [{"name": name, "at": at, "source": "Hobart Sporting Car Club, Regularity Enduro manual (v7.2, 2025 "
                      "draft), by its flag points", "licence": "none needed: a fact", "estimated": True}
                     for name, at in (("Skyline", [147.299369, -42.745862]), ("Calvins", [147.298009, -42.743945]))],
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
    # Every barrier on the photo, so the rule for unmapped tracks adds none. The ids aren't official turn numbers. The
    # low wall between the straight and the pit lane isn't here: it's the pit lane's.
    "barriers_complete": {"value": True, **TRACED},
    "barriers": [
        {"id": "t1_outer_a", "kind": "tyre", "rows": 3, "backing": "rail", **TRACED,
         "line": [
             [147.2913047, -42.7469983], [147.2915782, -42.7470764], [147.2918213, -42.7471478],
             [147.2920431, -42.7472103]]},
        {"id": "t1_outer_b", "kind": "rail", **TRACED,
         "line": [
             [147.2920431, -42.7472103], [147.2923683, -42.7473107], [147.2926113, -42.747362],
             [147.2928848, -42.7474066], [147.2932495, -42.7474178], [147.2936141, -42.7473932],
             [147.2939483, -42.7473352], [147.2941914, -42.7472549], [147.2944345, -42.7470764],
             [147.2946776, -42.7468577]]},
        {"id": "t1_inner", "kind": "tyre", "rows": 1, **TRACED,
         "line": [
             [147.2925506, -42.7465185], [147.2924138, -42.7466078], [147.2923136, -42.7467193],
             [147.2923531, -42.7468309], [147.2924898, -42.746938], [147.2927329, -42.7470541],
             [147.2929608, -42.7471232], [147.2932495, -42.7470652], [147.2935229, -42.746976],
             [147.2937052, -42.7468755], [147.2938876, -42.7467863], [147.2940395, -42.7467573],
             [147.294313, -42.746755]]},
        {"id": "pit_exit", "kind": "tyre", "rows": 4, "backing": "rail", **TRACED,
         "line": [
             [147.2939423, -42.7468711], [147.2942978, -42.7468198]]},
        {"id": "pit_corner", "kind": "rail", **TRACED,
         "line": [
             [147.2944193, -42.7465185], [147.2944102, -42.7466078], [147.2943373, -42.7467126]]},
        {"id": "start_right", "kind": "rail", **TRACED,
         "line": [
             [147.2947536, -42.7468979], [147.2949207, -42.7465855], [147.2951334, -42.7462507],
             [147.2953461, -42.7459607], [147.2955588, -42.7456706]]},
        {"id": "t9_outer", "kind": "tyre", "rows": 1, **TRACED,
         "line": [
             [147.2921252, -42.7463065], [147.2923075, -42.7462507], [147.2924898, -42.7461503],
             [147.2925962, -42.7460164]]},
        {"id": "t9_outer2", "kind": "tyre", "rows": 2, **TRACED,
         "line": [
             [147.2928089, -42.7458714], [147.292818, -42.7459897]]},
        {"id": "back_inner", "kind": "rail", **TRACED,
         "line": [
             [147.2936445, -42.7458826], [147.2940091, -42.7457263], [147.2943585, -42.7455367]]},
        {"id": "back_inner2", "kind": "rail", **TRACED,
         "line": [
             [147.2943433, -42.7455354], [147.2946107, -42.7454126]]},
        {"id": "ne_outer", "kind": "rail", **TRACED,
         "line": [
             [147.2980504, -42.74346], [147.2982935, -42.7436832], [147.2985974, -42.7439621],
             [147.2989013, -42.7442411], [147.2992051, -42.7445423], [147.299509, -42.7448213],
             [147.2996457, -42.7449373]]},
        {"id": "t4_outer", "kind": "tyre", "rows": 4, "backing": "rail", **TRACED,
         "line": [
             [147.2996457, -42.7449373], [147.299904, -42.7451337], [147.3001927, -42.7453568]]},
        {"id": "t4_outer2", "kind": "rail", **TRACED,
         "line": [
             [147.3001927, -42.7453568], [147.3004206, -42.745513]]},
        {"id": "t4_exit", "kind": "rail", **TRACED,
         "line": [
             [147.3002838, -42.7455367], [147.3000559, -42.7457821]]},
        {"id": "back_tyres", "kind": "tyre", "rows": 3, **TRACED,
         "line": [
             [147.2961057, -42.7446985], [147.2964704, -42.7445981], [147.2968958, -42.7444598]]},
        {"id": "back_tyres2", "kind": "tyre", "rows": 1, **TRACED, "estimated": True,
         "line": [
             [147.2958626, -42.7448369], [147.2961209, -42.7447365], [147.2965919, -42.7445981],
             [147.2968958, -42.7444977]]},
        {"id": "infield_gap", "kind": "rail", **TRACED,
         "line": [
             [147.2954524, -42.7454238], [147.2956499, -42.7452453], [147.2958626, -42.7450667]]},
        {"id": "t6_inner", "kind": "tyre", "rows": 3, **TRACED,
         "line": [
             [147.2971237, -42.7456482], [147.2972452, -42.7456594], [147.297382, -42.7457598]]},
        {"id": "t7_outer", "kind": "tyre", "rows": 1, **TRACED,
         "line": [
             [147.2971844, -42.745675], [147.2968958, -42.7457598], [147.2965767, -42.7458268],
             [147.2963792, -42.7459495], [147.2962121, -42.7461392], [147.2960905, -42.7463623],
             [147.296045, -42.7465855], [147.2960602, -42.7467863], [147.2960814, -42.7469313]]},
        {"id": "t8_outer", "kind": "tyre", "rows": 1, **TRACED,
         "line": [
             [147.2960602, -42.7469648], [147.2962273, -42.7471322], [147.2964704, -42.7472995],
             [147.2967438, -42.7473932], [147.296911, -42.7474222]]},
        {"id": "t8_inner", "kind": "rail", **TRACED,
         "line": [
             [147.2965615, -42.7463512], [147.2965372, -42.7465408], [147.2965555, -42.7467863],
             [147.296598, -42.7469827]]},
        {"id": "t5_hut", "kind": "tyre", "rows": 4, **TRACED,
         "line": [
             [147.299272, -42.7458602], [147.2993874, -42.7458826]]},
    ],
    # The bridge over the track and the pit lane, whose stairs OSM doesn't map: at the pit side they turn to run beside
    # the pit lane. Its height isn't known.
    "footbridges": [{"way": 1030896559, "colour": "dark",
                     "stairs": [{"end": "start", "lonlat": [[147.2956348, -42.7456337], [147.2956913, -42.7456779]]},
                                {"end": "end", "lonlat": [[147.2953859, -42.7455064], [147.2953069, -42.7455803]]}],
                     **PHOTO}],
    # The paddock's ground, whose edges show as a change of colour: the sealed yard behind the garages with the road
    # through it, the workshop's yard, the concrete pad and the gravel round the sheds.
    "paved_areas": [
        {"id": "yard", "surface": "asphalt", **TRACED,
         "outline": [
             [147.2946732, -42.7455304], [147.2947556, -42.7455369], [147.2948565, -42.7456108],
             [147.2949706, -42.7457588], [147.2949215, -42.7458196], [147.2948122, -42.7459048],
             [147.2945115, -42.7461509], [147.2944806, -42.7461915], [147.2945821, -42.7463691],
             [147.2945273, -42.7463936], [147.2946775, -42.7464336], [147.2945683, -42.7465552],
             [147.294495, -42.746515], [147.2944032, -42.7464411], [147.2943391, -42.7464372],
             [147.2942016, -42.7463607], [147.294119, -42.746307], [147.2939262, -42.7461524],
             [147.2937885, -42.7460382], [147.2938249, -42.7460084], [147.2939988, -42.7460309],
             [147.2941604, -42.7461545], [147.2943245, -42.7460611], [147.2940859, -42.7458851],
             [147.2941444, -42.7458822], [147.2942538, -42.7458011], [147.2943633, -42.7457401],
             [147.294491, -42.7456724], [147.2945728, -42.7455778]]},
        {"id": "workshop", "surface": "asphalt", **TRACED,
         "outline": [
             [147.2937834, -42.7460851], [147.2938442, -42.7461296], [147.2938224, -42.7461701],
             [147.2939053, -42.7462388], [147.2938615, -42.7462957], [147.2937957, -42.7463485],
             [147.2937181, -42.7462555], [147.2936574, -42.7462314], [147.2936517, -42.746199],
             [147.2937284, -42.7461136]]},
        {"id": "pad", "surface": "concrete", **TRACED,
         "outline": [
             [147.2940859, -42.7458851], [147.2943245, -42.7460611], [147.294164, -42.7461545],
             [147.2939713, -42.7460108], [147.294035, -42.7459365]]},
        {"id": "sheds", "surface": "gravel", **TRACED,
         "outline": [
             [147.2933663, -42.7464226], [147.2934982, -42.7463615], [147.2935646, -42.7464099],
             [147.2936751, -42.7464907], [147.2938019, -42.7464985], [147.2939062, -42.7464334],
             [147.2940161, -42.7463682], [147.294104, -42.7463194], [147.2941759, -42.7463759],
             [147.2940165, -42.7464574], [147.2938627, -42.7465429], [147.2937089, -42.7466406],
             [147.2935771, -42.746722], [147.2934671, -42.7467668], [147.2934393, -42.7467102],
             [147.2935494, -42.7466856], [147.2936372, -42.746614]]},
    ],
    # The way in, and the dirt track along the top of the bank by the start straight, which OSM has only as a footpath.
    "access_roads": [
        {"way": 183322757, "width_m": 5.5, **PHOTO},
        {"id": "bank", "surface": "dirt", "width_m": 5.0, **TRACED,
         "line": [
             [147.2949991, -42.746961], [147.2950297, -42.7468462], [147.2951022, -42.7466907],
             [147.2951751, -42.7466095], [147.2953207, -42.7464066], [147.2954661, -42.7461767],
             [147.2956118, -42.7460008], [147.2957574, -42.7457979], [147.2958024, -42.7456358],
             [147.2958479, -42.7455547]]},
    ],
    # The levelled strip along that bank, behind the rail. That people watch from it is our reading: it faces the start
    # and the way to it is the footbridge.
    "viewing_areas": [
        {"id": "start_bank", **TRACED,
         "outline": [
             [147.2956769, -42.745709], [147.2955949, -42.7458308], [147.2954948, -42.7459865],
             [147.2953856, -42.7461422], [147.2953036, -42.7462572], [147.2951946, -42.7464534],
             [147.2952313, -42.7464668], [147.2952585, -42.7463924], [147.2953586, -42.7462503],
             [147.295468, -42.7461217], [147.2955864, -42.7459592], [147.2956774, -42.7458239],
             [147.2957685, -42.7457054]]},
    ],
}
