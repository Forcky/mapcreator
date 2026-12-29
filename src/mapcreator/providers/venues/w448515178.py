"""Martinsville Speedway, Virginia (OSM way 448515178): the oval.

It's driven anticlockwise. The published lap is 0.526 miles, 0.847 km (Wikipedia); OpenStreetMap's comes to 0.83 km.
Its bends lean up to 12 degrees by the published figure and 8 in the 1 m heights.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

# The concrete wall round the outside, with a fence above it, as NASCAR's tracks have. A metre from the road's edge is our
# estimate.
OWN = {"source": "Our estimate", "licence": "none needed: our own", "estimated": True}
WALL = [
    [-79.8523288, 36.6342638], [-79.8524294, 36.634072], [-79.852524, 36.6338892], [-79.852625, 36.6337],
    [-79.8527246, 36.6335184], [-79.8528226, 36.6333189], [-79.852879, 36.6331056], [-79.8528367, 36.6328669],
    [-79.8526735, 36.6326743], [-79.8524094, 36.6325561], [-79.8521261, 36.6325413], [-79.8518466, 36.6326123],
    [-79.8516296, 36.632762], [-79.8514902, 36.6329586], [-79.8513965, 36.6331461], [-79.8513016, 36.6333362],
    [-79.8512036, 36.6335158], [-79.8510972, 36.6337046], [-79.8509923, 36.6338952], [-79.8508952, 36.6340781],
    [-79.850794, 36.6342677], [-79.8506938, 36.6344474], [-79.8505869, 36.6346376], [-79.8504952, 36.6348315],
    [-79.8504486, 36.6350584], [-79.8504993, 36.6352826], [-79.8506661, 36.6354824], [-79.8509137, 36.6356014],
    [-79.8512128, 36.6356223], [-79.8514808, 36.6355465], [-79.8517002, 36.6353909], [-79.8518405, 36.6352071],
    [-79.8519443, 36.6350103], [-79.8520328, 36.6348255], [-79.8521288, 36.6346354], [-79.8522258, 36.6344543],
    [-79.8523288, 36.6342638],
]

FACTS = {
    "name": {"value": "Martinsville Speedway", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the stand OpenStreetMap calls "Richard Petty Tower". Where on the front straight it is is our estimate.
    "start_line": {"line": [[-79.8522096, 36.6341686], [-79.8523128, 36.6342036]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 16, "source": "Read from the 1 m heights: how far the banking reaches",
              "licence": "none needed: a fact", "estimated": True},
    # OpenStreetMap's name.
    "pit_lane": {"ways": [402168723], **OSM},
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
