"""Circuit of the Americas, Texas (OSM way 118258940): the Grand Prix circuit, and the lap by the short course's link.

It's driven anticlockwise. The published lap is 5.514 km (Wikipedia); OpenStreetMap's comes to 5.52 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Circuit of the Americas", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # OpenStreetMap's start and finish point.
    "start_line": {"line": [[-97.6397941, 30.1319264], [-97.6398581, 30.1318555]],
                   "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    "width": {"value_m": 14, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap calls it "Pit Garages": 362 m by 31 m.
    "pit_buildings": [{"way": 376713391, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # OpenStreetMap's name.
    "pit_lane": {"ways": [514836373], **OSM},
    # OpenStreetMap calls the link "Short Course 1".
    "layouts": [{"way": 118258940, "key": "gp", "name": "Grand Prix", **OSM},
                {"way": 514820045, "key": "short", "name": "Short course", **OSM}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
