"""Circuit de Folembray, France (OSM way 113756422).

OpenStreetMap has it driven clockwise. The published lap is 2.05 km, 9 m wide (Le Repaire des Motards);
OpenStreetMap's comes to 2.03 km, 9.2 m wide.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Circuit de Folembray", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # OpenStreetMap's start and finish point.
    "start_line": {"line": [[3.3011724, 49.5444291], [3.3012594, 49.544359]],
                   "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    # OpenStreetMap calls it "Tour de Contrôle", the control tower.
    "pit_buildings": [{"way": 418771907, "kind": "tower", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # OpenStreetMap doesn't say it's the pit lane: it leaves before the start line and comes back after it.
    "pit_lane": {"ways": [461965829], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
