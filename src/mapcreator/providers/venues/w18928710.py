"""North Wilkesboro Speedway, North Carolina (OSM way 18928710): the oval.

It's driven anticlockwise. The published lap is 0.625 miles, 1.006 km (Wikipedia); OpenStreetMap's comes to 0.85 km.
Its bends lean 14 degrees by the published figure and 12 in the 1 m heights.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

# The concrete wall round the outside, with a fence above it, as NASCAR's tracks have. A metre from the road's edge is our
# estimate.
OWN = {"source": "Our estimate", "licence": "none needed: our own", "estimated": True}
WALL = [
    [-81.0714181, 36.1421106], [-81.0714259, 36.1423111], [-81.0714365, 36.1425092], [-81.0714456, 36.1427156],
    [-81.071453, 36.1429141], [-81.0714646, 36.1431147], [-81.0714896, 36.1433175], [-81.0715358, 36.1435194],
    [-81.0716122, 36.1437275], [-81.0717294, 36.1439196], [-81.0719071, 36.1440854], [-81.072138, 36.1442021],
    [-81.0724143, 36.1442583], [-81.0726852, 36.1442435], [-81.0729374, 36.1441709], [-81.0731603, 36.1440511],
    [-81.0733377, 36.1438845], [-81.0734507, 36.1436746], [-81.0734924, 36.1434637], [-81.0734939, 36.1432576],
    [-81.0734805, 36.1430576], [-81.073466, 36.1428604], [-81.0734546, 36.1426544], [-81.0734457, 36.1424561],
    [-81.0734333, 36.142256], [-81.0734114, 36.1420546], [-81.0733733, 36.1418526], [-81.0733036, 36.1416416],
    [-81.0731873, 36.1414474], [-81.0730059, 36.1412825], [-81.0727701, 36.1411709], [-81.0724937, 36.1411208],
    [-81.072227, 36.1411332], [-81.071972, 36.1411951], [-81.0717411, 36.1413122], [-81.0715676, 36.1414853],
    [-81.0714654, 36.141697], [-81.071425, 36.1419054], [-81.0714181, 36.1421106],
]

FACTS = {
    "name": {"value": "North Wilkesboro Speedway", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the main grandstand. Where on the front straight it is is our estimate.
    "start_line": {"line": [[-81.0733114, 36.1426569], [-81.0734225, 36.1426523]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 15, "source": "Read from the 1 m heights: how far the banking reaches",
              "licence": "none needed: a fact", "estimated": True},
    # OpenStreetMap's name.
    "pit_lane": {"ways": [377180179], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # The 1 m heights show the banking, and the road leans as they have it, up to this.
    "steep_banks": {"most_deg": 14, "source": "NASCAR's published banking (Wikipedia)", "licence": "none needed: a fact",
                    "estimated": False},
    # An oval has no ripple strips by rule.
    "oval": {"value": True, "source": "NASCAR's list of its tracks (Wikipedia)", "licence": "none needed: a fact", "estimated": False},
    "barriers_complete": {"value": True, **OWN},
    "barriers": [{"id": "outside", "kind": "concrete", "instead_of": [746641982], **OWN, "line": WALL}],
    "debris_fences": [{"id": "outside_fence", **OWN, "line": WALL}],
}
