"""Circuito do Estoril, Portugal (OSM way 363138868, Recta da Meta): the lap with the variante, and the one round the
Tanque corner in its place.

OpenStreetMap has it driven clockwise. The published laps are 4.182 and 4.163 km (Wikipedia); OpenStreetMap's come to
4.19 and 4.16 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Circuito do Estoril", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the pits.
    "start_line": {"line": [[-9.3930358, 38.7490135], [-9.3931408, 38.7490507]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap calls it "Pit Boxes": 248 m by 23 m.
    "pit_buildings": [{"way": 564953728, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # OpenStreetMap's name.
    "pit_lane": {"ways": [363050271], **OSM},
    # Matched to the published laps by their lengths.
    "layouts": [{"way": 363138868, "key": "gp", "name": "Grand Prix", **OSM},
                {"way": 38160804, "key": "tanque", "name": "Tanque corner", **OSM}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
