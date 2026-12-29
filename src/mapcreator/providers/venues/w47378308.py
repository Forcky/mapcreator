"""Slovakia Ring, Orechová Potôň, Slovakia (OSM way 47378308): Variant 4, the main lap.

OpenStreetMap has it driven clockwise. The published lap is 5.922 km (the operator); OpenStreetMap's comes to 5.92
km, and it has the road's width, 12 and 20 m. The chicane of Variant 4b isn't mapped.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Slovakia Ring", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the pit building.
    "start_line": {"line": [[17.5695938, 48.0547024], [17.5694712, 48.0547392]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    # The long building beside the pit lane, 226 m by 19 m.
    "pit_buildings": [{"way": 47361529, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # Two service roads, one way, past the pit building.
    "pit_lane": {"ways": [955299129, 955299131], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
