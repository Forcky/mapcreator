"""Bristol Motor Speedway, Tennessee (OSM way 116606212): the oval.

It's driven anticlockwise. The published lap is 0.533 miles, 0.858 km (Wikipedia); OpenStreetMap's comes to 0.85 km.
Its bends lean 26 to 28 degrees, and the straights 6.
"""

# The concrete wall round the outside, with a fence above it, as NASCAR's tracks have. A metre from the road's edge is our
# estimate.
OWN = {"source": "Our estimate", "licence": "none needed: our own", "estimated": True}
WALL = [
    [-82.2561397, 36.5160683], [-82.2561909, 36.5161384], [-82.2562423, 36.5162083], [-82.2562936, 36.5162779],
    [-82.2563445, 36.5163476], [-82.2563949, 36.5164174], [-82.2564451, 36.5164876], [-82.2564962, 36.5165582],
    [-82.2565496, 36.5166290], [-82.2566072, 36.5166992], [-82.2566711, 36.5167677], [-82.2567429, 36.5168326],
    [-82.2568237, 36.5168918], [-82.2569128, 36.5169434], [-82.2570090, 36.5169861], [-82.2571104, 36.5170193],
    [-82.2572154, 36.5170430], [-82.2573227, 36.5170574], [-82.2574313, 36.5170626], [-82.2575401, 36.5170583],
    [-82.2576480, 36.5170443], [-82.2577534, 36.5170205], [-82.2578548, 36.5169868], [-82.2579505, 36.5169438],
    [-82.2580393, 36.5168922], [-82.2581202, 36.5168330], [-82.2581924, 36.5167670], [-82.2582551, 36.5166949],
    [-82.2583076, 36.5166177], [-82.2583491, 36.5165359], [-82.2583785, 36.5164506], [-82.2583951, 36.5163629],
    [-82.2583984, 36.5162743], [-82.2583886, 36.5161861], [-82.2583667, 36.5161001], [-82.2583346, 36.5160172],
    [-82.2582950, 36.5159379], [-82.2582506, 36.5158621], [-82.2582041, 36.5157887], [-82.2581572, 36.5157166],
    [-82.2581106, 36.5156449], [-82.2580641, 36.5155731], [-82.2580175, 36.5155011], [-82.2579706, 36.5154291],
    [-82.2579234, 36.5153573], [-82.2578762, 36.5152857], [-82.2578291, 36.5152141], [-82.2577824, 36.5151426],
    [-82.2577362, 36.5150710], [-82.2576908, 36.5149992], [-82.2576459, 36.5149270], [-82.2576013, 36.5148545],
    [-82.2575563, 36.5147816], [-82.2575102, 36.5147084], [-82.2574614, 36.5146353], [-82.2574083, 36.5145627],
    [-82.2573488, 36.5144918], [-82.2572813, 36.5144240], [-82.2572043, 36.5143614], [-82.2571182, 36.5143062],
    [-82.2570246, 36.5142600], [-82.2569256, 36.5142231], [-82.2568233, 36.5141948], [-82.2567188, 36.5141744],
    [-82.2566123, 36.5141618], [-82.2565036, 36.5141575], [-82.2563928, 36.5141639], [-82.2562825, 36.5141840],
    [-82.2561783, 36.5142185], [-82.2560842, 36.5142623], [-82.2559979, 36.5143100], [-82.2559153, 36.5143588],
    [-82.2558334, 36.5144101], [-82.2557527, 36.5144676], [-82.2556785, 36.5145347], [-82.2556174, 36.5146111],
    [-82.2555716, 36.5146931], [-82.2555399, 36.5147781], [-82.2555206, 36.5148647], [-82.2555128, 36.5149521],
    [-82.2555163, 36.5150397], [-82.2555310, 36.5151265], [-82.2555564, 36.5152114], [-82.2555915, 36.5152934],
    [-82.2556343, 36.5153718], [-82.2556825, 36.5154468], [-82.2557339, 36.5155190], [-82.2557868, 36.5155892],
    [-82.2558397, 36.5156582], [-82.2558920, 36.5157270], [-82.2559434, 36.5157960], [-82.2559940, 36.5158655],
    [-82.2560443, 36.5159354], [-82.2560946, 36.5160057], [-82.2561397, 36.5160683],
]

FACTS = {
    "name": {"value": "Bristol Motor Speedway", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Near the end of the eastern straight, so that the whole grid behind it stands on the straight and none of it on the
    # bend's bank. Which straight is the front one, and where on it the line is, is our estimate.
    "start_line": {"line": [[-82.2565489, 36.5163969], [-82.2564333, 36.5164517]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    # The rows are closer than usual, for the same reason: the straight is 130 m long.
    "car_grid": {"row_pitch_m": 8.0, "pole": "left", "source": "Our estimate",
                 "licence": "none needed: our own", "estimated": True},
    "width": {"value_m": 12, "source": "Read from the 1 m heights: how far the banking reaches",
              "licence": "none needed: a fact", "estimated": True},
    "pit_lane": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # The 1 m heights show the banking, and the road leans as they have it, up to this.
    "steep_banks": {"most_deg": 28, "source": "NASCAR's published banking (Wikipedia)", "licence": "none needed: a fact",
                    "estimated": False},
    # An oval has no ripple strips by rule.
    "oval": {"value": True, "source": "NASCAR's list of its tracks (Wikipedia)", "licence": "none needed: a fact", "estimated": False},
    "barriers_complete": {"value": True, **OWN},
    "barriers": [{"id": "outside", "kind": "concrete", **OWN, "line": WALL}],
    "debris_fences": [{"id": "outside_fence", **OWN, "line": WALL}],
}
