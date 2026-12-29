"""Phoenix Raceway, Arizona (OSM way 29333335): the oval.

It's driven anticlockwise. The published lap is 1 mile, 1.609 km (Wikipedia); OpenStreetMap's comes to 1.66 km. Its
bends lean 8 to 11 degrees.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

# The concrete wall round the outside, with a fence above it, as NASCAR's tracks have. A metre from the road's edge is our
# estimate.
OWN = {"source": "Our estimate", "licence": "none needed: our own", "estimated": True}
WALL = [
    [-112.3095755, 33.3766013], [-112.3098038, 33.376537], [-112.3100271, 33.3764688], [-112.3102488, 33.3764004],
    [-112.3104806, 33.37633], [-112.310703, 33.3762637], [-112.3109259, 33.376198], [-112.311149, 33.3761323],
    [-112.3113722, 33.3760664], [-112.3115953, 33.3760002], [-112.3118284, 33.3759307], [-112.3120511, 33.3758643],
    [-112.3122738, 33.3757982], [-112.3124966, 33.3757328], [-112.3127197, 33.3756683], [-112.3129433, 33.3756045],
    [-112.3131782, 33.3755371], [-112.3134046, 33.3754662], [-112.3136295, 33.3753766], [-112.3138399, 33.3752548],
    [-112.3140177, 33.3750992], [-112.3141549, 33.3749186], [-112.3142544, 33.3747123], [-112.3143079, 33.3745049],
    [-112.3143206, 33.3742931], [-112.314291, 33.3740815], [-112.3142153, 33.3738766], [-112.3140945, 33.3736878],
    [-112.3139376, 33.3735215], [-112.3137463, 33.3733721], [-112.3135451, 33.3732507], [-112.3133315, 33.3731481],
    [-112.3131099, 33.373062], [-112.3128836, 33.3729892], [-112.3126555, 33.372926], [-112.3124167, 33.3728661],
    [-112.3121886, 33.3728115], [-112.3119597, 33.3727582], [-112.3117275, 33.3727083], [-112.3114882, 33.3726679],
    [-112.3112403, 33.3726473], [-112.3109755, 33.3726598], [-112.3107295, 33.3727091], [-112.3104991, 33.3727842],
    [-112.3102813, 33.372872], [-112.31007, 33.3729643], [-112.3098607, 33.3730579], [-112.3096425, 33.3731578],
    [-112.3094353, 33.373256], [-112.3092301, 33.3733565], [-112.3090264, 33.373458], [-112.3088234, 33.373559],
    [-112.30862, 33.3736585], [-112.3084152, 33.3737566], [-112.3081994, 33.3738606], [-112.3079935, 33.3739691],
    [-112.3077962, 33.3740975], [-112.3076221, 33.3742522], [-112.3074823, 33.3744295], [-112.3073783, 33.3746214],
    [-112.3073049, 33.3748315], [-112.3072658, 33.3750375], [-112.3072565, 33.3752461], [-112.307279, 33.375455],
    [-112.3073369, 33.3756603], [-112.3074323, 33.3758564], [-112.3075696, 33.376045], [-112.3077308, 33.3762058],
    [-112.3079151, 33.3763468], [-112.3081193, 33.3764669], [-112.308341, 33.3765638], [-112.3085768, 33.3766347],
    [-112.3088355, 33.3766773], [-112.3090889, 33.3766827], [-112.3093379, 33.376654], [-112.3095755, 33.3766013],
]

FACTS = {
    "name": {"value": "Phoenix Raceway", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the pit lane.
    "start_line": {"line": [[-112.3139805, 33.3749111], [-112.3140678, 33.3749637]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 17, "source": "Read from the 1 m heights: how far the banking reaches",
              "licence": "none needed: a fact", "estimated": True},
    # OpenStreetMap's name.
    "pit_lane": {"ways": [116681635], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # The 1 m heights show the banking, and the road leans as they have it, up to this.
    "steep_banks": {"most_deg": 11, "source": "NASCAR's published banking (Wikipedia)", "licence": "none needed: a fact",
                    "estimated": False},
    # An oval has no ripple strips by rule.
    "oval": {"value": True, "source": "NASCAR's list of its tracks (Wikipedia)", "licence": "none needed: a fact", "estimated": False},
    "barriers_complete": {"value": True, **OWN},
    "barriers": [{"id": "outside", "kind": "concrete", "instead_of": [122235868], **OWN, "line": WALL}],
    "debris_fences": [{"id": "outside_fence", **OWN, "line": WALL}],
}
