"""Silesia Ring, Poland (OSM way 631651845).

OpenStreetMap has it driven clockwise. The published lap is 3.636 km (Eska); OpenStreetMap's comes to 3.64 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Silesia Ring", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the pits.
    "start_line": {"line": [[18.0970789, 50.5288556], [18.0969997, 50.528781]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Eska: 12 m at the narrowest, 15 m on the start straight",
              "licence": "none needed: a fact", "estimated": False},
    # OpenStreetMap calls all three "Boksy", the pits.
    "pit_buildings": [{"way": 954645899, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True},
                      {"way": 954645900, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True},
                      {"way": 954645901, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # OpenStreetMap calls it "Aleja serwisowa", the pit lane.
    "pit_lane": {"ways": [954645902], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
