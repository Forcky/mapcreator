"""Milwaukee Mile, Wisconsin (OSM way 107508989): the oval.

It's driven anticlockwise. The published lap is 1.015 miles, 1.633 km (Wikipedia); OpenStreetMap's comes to 1.66 km.
Its bends lean 9.25 degrees by the published figure, and about 4 in the 1 m heights, which the road follows.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

# The concrete wall round the outside, with a fence above it, as NASCAR's tracks have. A metre from the road's edge is our
# estimate.
OWN = {"source": "Our estimate", "licence": "none needed: our own", "estimated": True}
WALL = [
    [-88.0120584, 43.017964], [-88.011802, 43.0178694], [-88.0115289, 43.0178052], [-88.0112457, 43.0177725],
    [-88.0109461, 43.0177727], [-88.0106629, 43.0178057], [-88.0103897, 43.017871], [-88.0101339, 43.0179683],
    [-88.009904, 43.0180964], [-88.0097076, 43.0182515], [-88.0095495, 43.0184276], [-88.0094255, 43.0186265],
    [-88.0093429, 43.0188251], [-88.0092902, 43.0190271], [-88.0092603, 43.0192295], [-88.0092458, 43.0194307],
    [-88.0092399, 43.0196305], [-88.009238, 43.0198292], [-88.0092366, 43.0200361], [-88.0092339, 43.0202337],
    [-88.0092294, 43.0204312], [-88.0092237, 43.0206291], [-88.009218, 43.0208273], [-88.0092135, 43.0210259],
    [-88.0092109, 43.0212336], [-88.0092101, 43.0214321], [-88.0092098, 43.0216301], [-88.009209, 43.021828],
    [-88.0092082, 43.0220264], [-88.0092097, 43.0222259], [-88.0092193, 43.0224272], [-88.0092453, 43.0226389],
    [-88.0092915, 43.0228408], [-88.0093631, 43.0230402], [-88.0094669, 43.0232345], [-88.0096113, 43.0234176],
    [-88.0097994, 43.0235797], [-88.0100229, 43.0237137], [-88.0102824, 43.023823], [-88.0105475, 43.0238997],
    [-88.0108248, 43.0239489], [-88.0111107, 43.0239678], [-88.0113993, 43.0239509], [-88.011679, 43.0238957],
    [-88.0119396, 43.023807], [-88.0121881, 43.0236859], [-88.0124008, 43.0235463], [-88.012584, 43.0233847],
    [-88.0127315, 43.0232041], [-88.012839, 43.0230092], [-88.012907, 43.0228068], [-88.0129437, 43.0226035],
    [-88.0129627, 43.0223932], [-88.0129732, 43.0221942], [-88.0129817, 43.021996], [-88.0129903, 43.0217981],
    [-88.0129987, 43.0215999], [-88.0130059, 43.0214014], [-88.0130118, 43.0211938], [-88.013016, 43.0209955],
    [-88.0130196, 43.0207973], [-88.0130235, 43.0205995], [-88.0130282, 43.0204017], [-88.013034, 43.020204],
    [-88.0130404, 43.0200059], [-88.0130457, 43.019798], [-88.0130463, 43.019598], [-88.0130375, 43.0193964],
    [-88.0130137, 43.0191939], [-88.0129702, 43.0189921], [-88.0129028, 43.0187924], [-88.0128054, 43.0185972],
    [-88.012666, 43.0184038], [-88.0124956, 43.0182348], [-88.0122915, 43.0180868], [-88.0120584, 43.017964],
]

FACTS = {
    "name": {"value": "Milwaukee Mile", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the pit lane.
    "start_line": {"line": [[-88.0097465, 43.018419], [-88.0096411, 43.0183726]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 16, "source": "Our estimate, from how far the lean of its bends reaches in the 1 m heights",
              "licence": "none needed: a fact", "estimated": True},
    # OpenStreetMap's name.
    "pit_lane": {"ways": [387019122], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # An oval has no ripple strips by rule.
    "oval": {"value": True, "source": "NASCAR's list of its tracks (Wikipedia)", "licence": "none needed: a fact", "estimated": False},
    "barriers_complete": {"value": True, **OWN},
    "barriers": [{"id": "outside", "kind": "concrete", **OWN, "line": WALL}],
    "debris_fences": [{"id": "outside_fence", **OWN, "line": WALL}],
}
