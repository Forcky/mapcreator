"""WeatherTech Raceway Laguna Seca, California (OSM way 10464852).

OpenStreetMap has it driven anticlockwise. The published lap is 3.602 km (Wikipedia); OpenStreetMap's comes to 3.60
km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "WeatherTech Raceway Laguna Seca", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the pit garages.
    "start_line": {"line": [[-121.7552179, 36.5879353], [-121.755308, 36.5879887]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # It stands along the pit lane, 117 m by 11 m.
    "pit_buildings": [{"way": 639859961, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # OpenStreetMap's name.
    "pit_lane": {"ways": [109859349], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
