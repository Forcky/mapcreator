"""Arctic Circle Raceway, Storforshei, Norway (OSM way 42990647), 30 km south of the Arctic Circle.

OpenStreetMap has it driven clockwise. The published lap is 3.753 km (Wikipedia); OpenStreetMap's comes to 3.74 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Arctic Circle Raceway", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the office building on the pit straight (OSM way 233133942), which we take for race control.
    "start_line": {"line": [[14.446505, 66.4237822], [14.4464819, 66.4236926]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Wikipedia: 11 to 13 m wide",
              "licence": "none needed: a fact", "estimated": True},
    # The long building beside the pit lane, 121 m by 6 m.
    "pit_buildings": [{"way": 233133941, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # The raceway between the track and the long building, which leaves the track and joins it again.
    "pit_lane": {"ways": [233133956], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
