"""Motorsport Arena Oschersleben, Germany (OSM way 89251023).

OpenStreetMap has it driven clockwise. The published lap is 3.696 km, or 3.668 as the motorcycles drive it, and 11 to
13 m wide (Wikipedia); OpenStreetMap's comes to 3.67 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Motorsport Arena Oschersleben", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # OpenStreetMap's start and finish point.
    "start_line": {"line": [[11.2786814, 52.0273793], [11.2787267, 52.0274649]],
                   "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    "width": {"value_m": 12, "source": "Wikipedia: 11 to 13 m",
              "licence": "none needed: a fact", "estimated": False},
    # OpenStreetMap calls them "Boxen / VIP-Loungen", the pits, and "Race-Tower".
    "pit_buildings": [{"way": 308724628, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True},
                      {"way": 299676772, "kind": "tower", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # The longer of the two lanes OpenStreetMap calls "Boxengasse", which leaves the track and comes back to it.
    "pit_lane": {"ways": [89254337], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
