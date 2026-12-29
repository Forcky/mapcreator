"""Tor Poznań, Poland (OSM way 215071407, Prosta startowa, the start straight).

It's driven clockwise, and the published lap is 4.083 km, 12 m wide (a 2025 race's supplementary regulations);
OpenStreetMap's comes to 4.07 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Tor Poznań", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the three-storey tower along the pit lane.
    "start_line": {"line": [[16.8065168, 52.4203416], [16.8065111, 52.4202517]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "The organiser of a race there in 2025",
              "licence": "none needed: a fact", "estimated": False},
    # It stands along the pit lane, 114 m by 10 m.
    "pit_buildings": [{"way": 536771663, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # OpenStreetMap calls it "Depot".
    "pit_lane": {"ways": [215071406], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
