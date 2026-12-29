"""World Wide Technology Raceway, Illinois (OSM way 180008394): the oval.

It's driven anticlockwise. The published lap is 1.25 miles, 2.012 km (Wikipedia); OpenStreetMap's comes to 2.04 km.
Its bends lean 11 degrees at one end and 9 at the other.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

# The concrete wall round the outside, with a fence above it, as NASCAR's tracks have. A metre from the road's edge is our
# estimate.
OWN = {"source": "Our estimate", "licence": "none needed: our own", "estimated": True}
WALL = [
    [-90.1340139, 38.6520816], [-90.134053, 38.6522775], [-90.1340931, 38.6524735], [-90.1341346, 38.6526694],
    [-90.1341781, 38.6528652], [-90.1342254, 38.6530695], [-90.134272, 38.6532645], [-90.1343187, 38.6534591],
    [-90.1343656, 38.6536542], [-90.134419, 38.6538514], [-90.1344957, 38.6540502], [-90.134613, 38.6542401],
    [-90.1347659, 38.6544114], [-90.1349603, 38.6545702], [-90.1351795, 38.6546937], [-90.1354176, 38.6547867],
    [-90.1356678, 38.6548547], [-90.1359299, 38.6548956], [-90.1361995, 38.6549018], [-90.1364657, 38.6548704],
    [-90.1367196, 38.6548069], [-90.1369691, 38.6547148], [-90.1371931, 38.654606], [-90.1374004, 38.654474],
    [-90.1375768, 38.6543134], [-90.1377215, 38.6541417], [-90.1378275, 38.6539444], [-90.1379001, 38.6537509],
    [-90.1379526, 38.6535465], [-90.1379628, 38.6533362], [-90.1379322, 38.6531207], [-90.1378781, 38.6529217],
    [-90.1378127, 38.652728], [-90.137744, 38.6525369], [-90.1376753, 38.6523465], [-90.1376073, 38.6521559],
    [-90.1375399, 38.6519651], [-90.1374728, 38.6517742], [-90.1374027, 38.6515745], [-90.1373357, 38.6513835],
    [-90.1372686, 38.6511924], [-90.1372014, 38.6510014], [-90.1371339, 38.6508104], [-90.1370662, 38.6506195],
    [-90.1369983, 38.6504286], [-90.1369302, 38.6502378], [-90.1368591, 38.6500383], [-90.136791, 38.6498476],
    [-90.1367231, 38.6496568], [-90.1366555, 38.6494661], [-90.1365882, 38.6492752], [-90.1365214, 38.6490843],
    [-90.1364551, 38.6488933], [-90.1363892, 38.6487022], [-90.1363235, 38.6485109], [-90.1362537, 38.6483105],
    [-90.1361835, 38.6481187], [-90.1361055, 38.647927], [-90.1360131, 38.6477368], [-90.135888, 38.6475485],
    [-90.1357001, 38.6473872], [-90.1354881, 38.647264], [-90.1352552, 38.6471603], [-90.1349821, 38.6470922],
    [-90.1347125, 38.6470727], [-90.1344449, 38.6470903], [-90.1341839, 38.6471431], [-90.1339381, 38.6472344],
    [-90.1337213, 38.6473654], [-90.1335465, 38.6475292], [-90.1334155, 38.6477129], [-90.1333221, 38.6479094],
    [-90.1332736, 38.6481293], [-90.1332798, 38.6483388], [-90.1333107, 38.6485392], [-90.1333478, 38.648736],
    [-90.1333865, 38.6489321], [-90.1334256, 38.6491279], [-90.1334646, 38.6493235], [-90.1335031, 38.6495192],
    [-90.1335433, 38.6497239], [-90.1335817, 38.6499197], [-90.1336203, 38.6501156], [-90.1336593, 38.6503114],
    [-90.1336986, 38.6505072], [-90.1337382, 38.6507029], [-90.1337778, 38.6508986], [-90.1338174, 38.6510942],
    [-90.1338585, 38.6512987], [-90.1338977, 38.6514944], [-90.1339365, 38.65169], [-90.1339751, 38.6518858],
    [-90.1340139, 38.6520816],
]

FACTS = {
    "name": {"value": "World Wide Technology Raceway: oval", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the main grandstand. Where on the front straight it is is our estimate.
    "start_line": {"line": [[-90.1365549, 38.649543], [-90.1366657, 38.6495189]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 15, "source": "Read from the 1 m heights: how far the banking reaches",
              "licence": "none needed: a fact", "estimated": True},
    # OpenStreetMap's names, and the ways that join them.
    "pit_lane": {"ways": [585157405, 1112502971, 585163203], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # The 1 m heights show the banking, and the road leans as they have it, up to this.
    "steep_banks": {"most_deg": 11, "source": "NASCAR's published banking (Wikipedia)", "licence": "none needed: a fact",
                    "estimated": False},
    # An oval has no ripple strips by rule.
    "oval": {"value": True, "source": "NASCAR's list of its tracks (Wikipedia)", "licence": "none needed: a fact", "estimated": False},
    "barriers_complete": {"value": True, **OWN},
    "barriers": [{"id": "outside", "kind": "concrete", **OWN, "line": WALL}],
    "debris_fences": [{"id": "outside_fence", **OWN, "line": WALL}],
}
