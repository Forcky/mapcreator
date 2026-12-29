"""Sanair Super Speedway, Quebec (OSM way 952684225): the tri-oval, which IndyCars raced from 1984 to 1986.

OpenStreetMap has it driven anticlockwise. The published lap is 0.826 miles, 1.329 km (Wikipedia); OpenStreetMap's
comes to 1.30 km. Its bends lean about 5 degrees in the 1 m heights, and its straights 3 to 4, which the road
follows.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

# The concrete wall round the outside, with a fence above it, as NASCAR's tracks have. A metre from the road's edge is our
# estimate.
OWN = {"source": "Our estimate", "licence": "none needed: our own", "estimated": True}
WALL = [
    [-72.8771349, 45.5304452], [-72.877342, 45.5303099], [-72.8775473, 45.530166], [-72.8777368, 45.5300037],
    [-72.8778886, 45.529816], [-72.8779777, 45.5296055], [-72.877988, 45.5293848], [-72.8779164, 45.5291695],
    [-72.8777555, 45.5289662], [-72.8775253, 45.5288112], [-72.8772471, 45.5287095], [-72.8769591, 45.5286517],
    [-72.876676, 45.5286142], [-72.8763962, 45.5285828], [-72.8761166, 45.5285534], [-72.8758362, 45.5285259],
    [-72.8755564, 45.5285003], [-72.8752786, 45.5284742], [-72.8750017, 45.5284455], [-72.8747215, 45.5284157],
    [-72.8744318, 45.5283939], [-72.8741327, 45.5283946], [-72.8738336, 45.5284283], [-72.8735334, 45.5285027],
    [-72.8732699, 45.5286108], [-72.8730396, 45.5287513], [-72.8728498, 45.5289182], [-72.8727042, 45.5291045],
    [-72.8726025, 45.529303], [-72.8725399, 45.5295067], [-72.8725064, 45.52971], [-72.8724875, 45.5299097],
    [-72.8724721, 45.5301079], [-72.872461, 45.5303085], [-72.8724625, 45.530511], [-72.8724771, 45.530712],
    [-72.8724984, 45.5309105], [-72.8725232, 45.5311179], [-72.8725582, 45.5313205], [-72.8726267, 45.5315262],
    [-72.87275, 45.5317243], [-72.8729333, 45.5319002], [-72.8731689, 45.5320422], [-72.8734426, 45.5321432],
    [-72.87374, 45.5322006], [-72.8740491, 45.5322117], [-72.8743555, 45.5321726], [-72.8746386, 45.5320854],
    [-72.8748868, 45.5319658], [-72.8751069, 45.5318304], [-72.8753108, 45.5316895], [-72.8755084, 45.5315486],
    [-72.875716, 45.5314044], [-72.8759186, 45.5312689], [-72.8761242, 45.5311338], [-72.87633, 45.5309968],
    [-72.8765327, 45.5308574], [-72.8767323, 45.5307175], [-72.8769318, 45.5305799], [-72.8771349, 45.5304452],
]

FACTS = {
    "name": {"value": "Sanair Super Speedway", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the pit lane.
    "start_line": {"line": [[-72.8731566, 45.5288596], [-72.873061, 45.5287996]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 18, "source": "Our estimate, from how far its lean reaches in the 1 m heights",
              "licence": "none needed: a fact", "estimated": True},
    # OpenStreetMap's name.
    "pit_lane": {"ways": [952684226], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # An oval has no ripple strips by rule.
    "oval": {"value": True, "source": "NASCAR's list of its tracks (Wikipedia)", "licence": "none needed: a fact", "estimated": False},
    "barriers_complete": {"value": True, **OWN},
    "barriers": [{"id": "outside", "kind": "concrete", **OWN, "line": WALL}],
    "debris_fences": [{"id": "outside_fence", **OWN, "line": WALL}],
}
