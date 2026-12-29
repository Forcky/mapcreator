"""Rudskogen Motorsenter, Rakkestad, Norway (OSM way 229179235).

OpenStreetMap has it driven clockwise. The published lap is 3.254 km (Wikipedia); OpenStreetMap's comes to 3.24 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Rudskogen Motorsenter", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the garages.
    "start_line": {"line": [[11.2632618, 59.3654656], [11.2630867, 59.365476]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate, between the grass OpenStreetMap maps either side",
              "licence": "none needed: a fact", "estimated": True},
    # OpenStreetMap calls them garages.
    "pit_buildings": [{"way": 461740825, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # A one-way service road past the garages, inside OpenStreetMap's own outline of the pit lane.
    "pit_lane": {"ways": [229179247], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
