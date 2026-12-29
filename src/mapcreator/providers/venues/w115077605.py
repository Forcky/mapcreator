"""Lausitzring, Germany (OSM way 115077605): the Grand Prix circuit that takes in the oval's banked first corner. The
oval by itself is a track of its own.

OpenStreetMap has it driven anticlockwise. The published lap is 4.601 km (Wikipedia, since 2021); OpenStreetMap's
comes to 4.59 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Lausitzring", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # OpenStreetMap's start and finish point.
    "start_line": {"line": [[13.9282296, 51.5350499], [13.9281883, 51.5351362]],
                   "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    "width": {"value_m": 12, "source": "OpenStreetMap: the gap between the grass it maps either side",
              "licence": "none needed: a fact", "estimated": True},
    # OpenStreetMap calls them "Boxen 11-55" and "Boxen 1-10", the pits.
    "pit_buildings": [{"way": 34386049, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True},
                      {"way": 34401925, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # OpenStreetMap tags the three as a pit lane, without a name.
    "pit_lane": {"ways": [357088477, 766116000, 452077724], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
