"""Bristol Motor Speedway, Tennessee (OSM way 116606212): the oval.

It's driven anticlockwise. The published lap is 0.533 miles, 0.858 km (Wikipedia); OpenStreetMap's comes to 0.85 km.
Its bends lean 26 to 28 degrees, and the straights 6.
"""

# The concrete wall round the outside, with a fence above it, as NASCAR's tracks have. A metre from the road's edge is our
# estimate.
OWN = {"source": "Our estimate", "licence": "none needed: our own", "estimated": True}
WALL = [
    [-82.2561824, 36.5142124], [-82.2559483, 36.5143123], [-82.2557524, 36.5144556], [-82.2556016, 36.5146436],
    [-82.2555244, 36.51485], [-82.2555222, 36.5150651], [-82.2555853, 36.5152705], [-82.2556955, 36.5154675],
    [-82.2558216, 36.5156425], [-82.2559527, 36.5158107], [-82.2560801, 36.5159785], [-82.2562079, 36.5161567],
    [-82.2563287, 36.5163295], [-82.2564529, 36.5165022], [-82.2565869, 36.516673], [-82.2567569, 36.5168432],
    [-82.2569735, 36.5169716], [-82.2572242, 36.5170428], [-82.257488, 36.517061], [-82.2577505, 36.5170215],
    [-82.2579982, 36.5169176], [-82.2581905, 36.5167693], [-82.2583268, 36.5165845], [-82.2583928, 36.5163748],
    [-82.2583771, 36.5161498], [-82.2582985, 36.5159495], [-82.2581909, 36.5157657], [-82.2580767, 36.5155893],
    [-82.2579563, 36.5154058], [-82.257839, 36.5152309], [-82.2577236, 36.5150573], [-82.2576156, 36.5148817],
    [-82.2575035, 36.5146933], [-82.2573722, 36.5145148], [-82.2571938, 36.5143574], [-82.2569706, 36.5142416],
    [-82.2567069, 36.5141737], [-82.2564414, 36.5141644], [-82.2561824, 36.5142124],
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
