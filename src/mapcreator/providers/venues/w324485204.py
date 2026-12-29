"""Nashville Fairgrounds Speedway, Tennessee (OSM way 324485204): the oval.

It's driven anticlockwise. The published lap is 0.596 miles, 0.959 km (Wikipedia); OpenStreetMap's comes to 0.91 km.
Its bends lean 18 degrees.
"""

# The concrete wall round the outside, with a fence above it, as NASCAR's tracks have. A metre from the road's edge is our
# estimate.
OWN = {"source": "Our estimate", "licence": "none needed: our own", "estimated": True}
WALL = [
    [-86.7633055, 36.1298918], [-86.763322, 36.1296808], [-86.7632706, 36.1294552], [-86.7631468, 36.1292605],
    [-86.7629637, 36.1291006], [-86.762724, 36.1289818], [-86.7624662, 36.1289216], [-86.7621977, 36.1289172],
    [-86.7619247, 36.1289752], [-86.7616934, 36.1290908], [-86.7615145, 36.1292561], [-86.761395, 36.1294608],
    [-86.7613368, 36.1296665], [-86.7613075, 36.1298665], [-86.761276, 36.1300694], [-86.7612372, 36.1302635],
    [-86.7611966, 36.1304597], [-86.761157, 36.1306652], [-86.7611192, 36.1308603], [-86.761077, 36.1310539],
    [-86.7610291, 36.1312579], [-86.7609922, 36.131461], [-86.7609988, 36.131687], [-86.7610832, 36.1318971],
    [-86.7612383, 36.1320766], [-86.7614551, 36.1322205], [-86.7616998, 36.13231], [-86.7619669, 36.1323433],
    [-86.7622468, 36.1323112], [-86.7624922, 36.1322214], [-86.7626993, 36.1320808], [-86.7628545, 36.1318887],
    [-86.7629361, 36.1316849], [-86.7629781, 36.1314834], [-86.7630136, 36.1312791], [-86.7630535, 36.1310854],
    [-86.7630969, 36.13089], [-86.7631394, 36.1306843], [-86.7631774, 36.1304883], [-86.7632175, 36.130294],
    [-86.7632636, 36.1300908], [-86.7633055, 36.1298918],
]

FACTS = {
    "name": {"value": "Nashville Fairgrounds Speedway", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the main grandstand. Where on the front straight it is is our estimate.
    "start_line": {"line": [[-86.7629817, 36.1307779], [-86.7630913, 36.1307929]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 15, "source": "Read from the 1 m heights: how far the banking reaches",
              "licence": "none needed: a fact", "estimated": True},
    "pit_lane": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # The 1 m heights show the banking, and the road leans as they have it, up to this.
    "steep_banks": {"most_deg": 18, "source": "NASCAR's published banking (Wikipedia)", "licence": "none needed: a fact",
                    "estimated": False},
    # An oval has no ripple strips by rule.
    "oval": {"value": True, "source": "NASCAR's list of its tracks (Wikipedia)", "licence": "none needed: a fact", "estimated": False},
    "barriers_complete": {"value": True, **OWN},
    "barriers": [{"id": "outside", "kind": "concrete", **OWN, "line": WALL}],
    "debris_fences": [{"id": "outside_fence", **OWN, "line": WALL}],
}
