"""Taupō International Motorsport Park, New Zealand (OSM way 90114329): Track 1, with Tracks 2 and 4 as layouts.

It's driven anticlockwise (Toyota Racing New Zealand's track guide). The published lap is 3.32 km (MotorSport New
Zealand); OpenStreetMap's comes to 3.40 km, and it has the road's width, 11.3 to 17 m.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Taupō International Motorsport Park", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the row of garages. The line is at the front of the grid (NZIGP, written driver briefing,
    # March 2026), but no source we may use says where that is.
    "start_line": {"line": [[176.1465668, -38.6626123], [176.1466451, -38.6625463]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    # The three long buildings in a row beside the pit lane.
    "pit_buildings": [{"way": 377811979, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True},
                      {"way": 377812001, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True},
                      {"way": 377812089, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # OpenStreetMap doesn't say these three are the pit lane: they run beside the garages, 15 m wide, and leave and
    # join the main straight.
    "pit_lane": {"ways": [1588463108, 1111695334, 1588463109], **OSM},
    # Matched to the numbered tracks by their lengths: 2.29 km against 2.2 published, and 3.41 km against 3.4
    # (racingcircuits.info).
    "layouts": [{"way": 90114329, "key": "track1", "name": "Track 1", **OSM},
                {"way": 90114338, "key": "track2", "name": "Track 2", **OSM},
                {"way": 1266786789, "key": "track4", "name": "Track 4", **OSM}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
