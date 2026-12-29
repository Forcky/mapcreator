"""Iowa Speedway, Iowa (OSM way 119238784): the oval.

It's driven anticlockwise. The published lap is 0.875 miles, 1.408 km (Wikipedia); OpenStreetMap's comes to 1.43 km.
Its bends lean 12 to 14 degrees.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

# The concrete wall round the outside, with a fence above it, as NASCAR's tracks have. A metre from the road's edge is our
# estimate.
OWN = {"source": "Our estimate", "licence": "none needed: our own", "estimated": True}
WALL = [
    [-93.0148788, 41.6737115], [-93.0147068, 41.6735559], [-93.0145197, 41.6733994], [-93.0143362, 41.673254],
    [-93.0141481, 41.6731116], [-93.0139516, 41.6729728], [-93.0137309, 41.6728363], [-93.0135071, 41.6727194],
    [-93.0132796, 41.6726131], [-93.0130473, 41.6725113], [-93.0127854, 41.6724163], [-93.0125121, 41.6723545],
    [-93.0122295, 41.6723302], [-93.0119351, 41.6723407], [-93.0116587, 41.6723824], [-93.0113932, 41.6724555],
    [-93.0111462, 41.6725589], [-93.0109145, 41.6726966], [-93.0107236, 41.672853], [-93.0105673, 41.6730294],
    [-93.0104446, 41.673231], [-93.01037, 41.6734361], [-93.0103422, 41.6736486], [-93.0103638, 41.6738613],
    [-93.0104337, 41.6740756], [-93.0105348, 41.6742697], [-93.0106616, 41.6744534], [-93.0108082, 41.6746266],
    [-93.0109742, 41.6747975], [-93.0111374, 41.6749552], [-93.0113007, 41.6751109], [-93.0114706, 41.6752739],
    [-93.0116327, 41.6754303], [-93.0117949, 41.6755868], [-93.0119568, 41.6757431], [-93.0121248, 41.6759069],
    [-93.0122846, 41.6760644], [-93.0124465, 41.6762226], [-93.0126248, 41.6763865], [-93.0128118, 41.6765368],
    [-93.0130188, 41.6766745], [-93.0132462, 41.6767948], [-93.0135052, 41.6768973], [-93.0137711, 41.6769679],
    [-93.0140492, 41.6770071], [-93.0143318, 41.677013], [-93.0146237, 41.6769855], [-93.014895, 41.6769287],
    [-93.0151538, 41.6768396], [-93.0153979, 41.6767081], [-93.015593, 41.6765528], [-93.0157521, 41.6763798],
    [-93.0158797, 41.676193], [-93.0159745, 41.6759831], [-93.0160197, 41.6757729], [-93.0160198, 41.6755615],
    [-93.0159795, 41.6753451], [-93.0159115, 41.6751449], [-93.0158226, 41.6749515], [-93.0157185, 41.674764],
    [-93.0155976, 41.6745734], [-93.015473, 41.6743951], [-93.0153406, 41.6742201], [-93.0151995, 41.6740484],
    [-93.0150412, 41.6738734], [-93.0148788, 41.6737115],
]

FACTS = {
    "name": {"value": "Iowa Speedway", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the pit lane.
    "start_line": {"line": [[-93.0130973, 41.6727235], [-93.0131605, 41.6726469]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 18, "source": "Read from the 1 m heights: how far the banking reaches",
              "licence": "none needed: a fact", "estimated": True},
    # OpenStreetMap's name.
    "pit_lane": {"ways": [920711271], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # The 1 m heights show the banking, and the road leans as they have it, up to this.
    "steep_banks": {"most_deg": 14, "source": "NASCAR's published banking (Wikipedia)", "licence": "none needed: a fact",
                    "estimated": False},
    # An oval has no ripple strips by rule.
    "oval": {"value": True, "source": "NASCAR's list of its tracks (Wikipedia)", "licence": "none needed: a fact", "estimated": False},
    "barriers_complete": {"value": True, **OWN},
    "barriers": [{"id": "outside", "kind": "concrete", **OWN, "line": WALL}],
    "debris_fences": [{"id": "outside_fence", **OWN, "line": WALL}],
}
