"""Richmond Raceway, Virginia (OSM way 452377300): the oval.

It's driven anticlockwise. The published lap is 0.75 miles, 1.207 km (Wikipedia); OpenStreetMap's comes to 1.18 km.
Its bends lean 14 degrees, and the front straight 8.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

# The concrete wall round the outside, with a fence above it, as NASCAR's tracks have. A metre from the road's edge is our
# estimate.
OWN = {"source": "Our estimate", "licence": "none needed: our own", "estimated": True}
WALL = [
    [-77.4168406, 37.5931068], [-77.4169775, 37.593291], [-77.4171608, 37.5934482], [-77.4173956, 37.593574],
    [-77.4176503, 37.5936482], [-77.4179177, 37.5936742], [-77.4181823, 37.5936586], [-77.4184356, 37.5936144],
    [-77.4186773, 37.593558], [-77.4189249, 37.5935007], [-77.4191639, 37.5934512], [-77.4194056, 37.5934031],
    [-77.4196479, 37.5933535], [-77.4198894, 37.5933014], [-77.4201295, 37.5932482], [-77.4203795, 37.5931939],
    [-77.4206193, 37.5931452], [-77.4208614, 37.5930979], [-77.4211066, 37.5930447], [-77.4213513, 37.5929726],
    [-77.421584, 37.5928673], [-77.4217927, 37.592715], [-77.421943, 37.592536], [-77.4220395, 37.5923358],
    [-77.42208, 37.592124], [-77.4220632, 37.5919104], [-77.4219907, 37.5917046], [-77.4218592, 37.5915068],
    [-77.421681, 37.5913439], [-77.4214595, 37.5912199], [-77.4212169, 37.5911357], [-77.420968, 37.5910789],
    [-77.4207168, 37.5910398], [-77.4204526, 37.591013], [-77.4201988, 37.5909991], [-77.4199441, 37.5909968],
    [-77.4196893, 37.591007], [-77.4194353, 37.5910307], [-77.4191839, 37.5910687], [-77.4189256, 37.5911236],
    [-77.4186845, 37.5911887], [-77.4184493, 37.5912626], [-77.4182177, 37.5913435], [-77.4179894, 37.591435],
    [-77.4177697, 37.5915412], [-77.4175531, 37.5916651], [-77.4173556, 37.5917915], [-77.4171651, 37.5919275],
    [-77.4169895, 37.5920835], [-77.4168497, 37.5922658], [-77.4167607, 37.5924678], [-77.4167274, 37.5926902],
    [-77.4167555, 37.5929036], [-77.4168406, 37.5931068],
]

FACTS = {
    "name": {"value": "Richmond Raceway", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the stand OpenStreetMap calls "Capital". Where on the front straight it is is our estimate.
    "start_line": {"line": [[-77.4189556, 37.5912298], [-77.4189303, 37.591142]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 15, "source": "Read from the 1 m heights: how far the banking reaches",
              "licence": "none needed: a fact", "estimated": True},
    # OpenStreetMap's name.
    "pit_lane": {"ways": [452377296], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # The 1 m heights show the banking, and the road leans as they have it, up to this.
    "steep_banks": {"most_deg": 14, "source": "NASCAR's published banking (Wikipedia)", "licence": "none needed: a fact",
                    "estimated": False},
    # An oval has no ripple strips by rule.
    "oval": {"value": True, "source": "NASCAR's list of its tracks (Wikipedia)", "licence": "none needed: a fact", "estimated": False},
    "barriers_complete": {"value": True, **OWN},
    "barriers": [{"id": "outside", "kind": "concrete", **OWN, "line": WALL}],
    "debris_fences": [{"id": "outside_fence", **OWN, "line": WALL}],
    # The Capital and Dogwood grandstands, which OpenStreetMap has as stadiums.
    "stands": [{"way": k, "source": "The raceway's seating plan (richmondraceway.com)", "licence": "none needed: a fact",
                "estimated": False} for k in (452377297, 708745792)],
}
