"""Indianapolis Raceway Park, Indiana (OSM way 123830268): the oval.

It's driven anticlockwise. The published lap is 0.686 miles, 1.104 km (Wikipedia); OpenStreetMap's comes to 1.06 km.
Its bends lean 12 degrees by the published figure and 7 in the 1 m heights.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

# The concrete wall round the outside, with a fence above it, as NASCAR's tracks have. A metre from the road's edge is our
# estimate.
OWN = {"source": "Our estimate", "licence": "none needed: our own", "estimated": True}
WALL = [
    [-86.3419108, 39.8125184], [-86.3419059, 39.8123194], [-86.3419003, 39.8121128], [-86.3418987, 39.8119159],
    [-86.3418984, 39.8117073], [-86.3418817, 39.811501], [-86.3418153, 39.8112914], [-86.3416804, 39.8110935],
    [-86.341517, 39.8109277], [-86.3413139, 39.8107808], [-86.3410546, 39.8106735], [-86.3407907, 39.8106163],
    [-86.3405167, 39.8105953], [-86.3402267, 39.810622], [-86.3399659, 39.810696], [-86.3397219, 39.8108117],
    [-86.3395167, 39.8109517], [-86.339348, 39.8111223], [-86.3392315, 39.8113302], [-86.3391841, 39.8115401],
    [-86.3391789, 39.8117553], [-86.3391894, 39.8119546], [-86.3391975, 39.8121508], [-86.3391993, 39.8123566],
    [-86.3391993, 39.8125552], [-86.3392017, 39.8127541], [-86.3392054, 39.8129612], [-86.3392076, 39.8131591],
    [-86.3392122, 39.8133595], [-86.3392349, 39.8135737], [-86.3392947, 39.8137798], [-86.3394143, 39.8139842],
    [-86.3395835, 39.8141549], [-86.3397963, 39.8142928], [-86.3400527, 39.8143965], [-86.3403187, 39.8144544],
    [-86.3406062, 39.8144711], [-86.3408801, 39.8144448], [-86.3411422, 39.8143776], [-86.3413923, 39.8142663],
    [-86.3415991, 39.8141245], [-86.3417637, 39.8139514], [-86.3418772, 39.8137439], [-86.3419258, 39.8135347],
    [-86.341933, 39.8133286], [-86.3419234, 39.8131198], [-86.3419155, 39.8129233], [-86.3419127, 39.8127172],
    [-86.3419108, 39.8125184],
]

FACTS = {
    "name": {"value": "Indianapolis Raceway Park: oval", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the stand OpenStreetMap calls "Oval Grandstand". Where on the front straight it is is our
    # estimate.
    "start_line": {"line": [[-86.3417573, 39.8124116], [-86.3418742, 39.81241]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 15, "source": "Read from the 1 m heights: how far the banking reaches",
              "licence": "none needed: a fact", "estimated": True},
    # OpenStreetMap's name.
    "pit_lane": {"ways": [531132316], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # The 1 m heights show the banking, and the road leans as they have it, up to this.
    "steep_banks": {"most_deg": 12, "source": "NASCAR's published banking (Wikipedia)", "licence": "none needed: a fact",
                    "estimated": False},
    # An oval has no ripple strips by rule.
    "oval": {"value": True, "source": "NASCAR's list of its tracks (Wikipedia)", "licence": "none needed: a fact", "estimated": False},
    "barriers_complete": {"value": True, **OWN},
    "barriers": [{"id": "outside", "kind": "concrete", **OWN, "line": WALL}],
    "debris_fences": [{"id": "outside_fence", **OWN, "line": WALL}],
}
