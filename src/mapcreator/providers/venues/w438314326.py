"""Anderstorp Raceway, Sweden (OSM way 438314326, Flygrakan, the runway): the Grand Prix lap.

OpenStreetMap has it driven clockwise. The published lap is 4.025 km (Wikipedia); OpenStreetMap's comes to 4.01 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Anderstorp Raceway", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the pit building: the start moved to the pit straight from the one before the Startkurvan
    # (racingcircuits.info).
    "start_line": {"line": [[13.5999283, 57.261952], [13.5997877, 57.262]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    # It stands beside the pit lane, 116 m by 34 m.
    "pit_buildings": [{"way": 438314332, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # OpenStreetMap's name.
    "pit_lane": {"ways": [438314330], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
