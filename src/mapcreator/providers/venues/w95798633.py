"""Circuit Paul Armagnac, Nogaro, France (OSM way 95798633).

It's raced clockwise, and the published lap is 3.636 km, 12 m wide (Wikipedia); OpenStreetMap's comes to 3.51 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Circuit Paul Armagnac", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # OpenStreetMap's start and finish point.
    "start_line": {"line": [[-0.0405955, 43.7706293], [-0.0404894, 43.7706763]],
                   "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    "width": {"value_m": 12, "source": "Wikipedia",
              "licence": "none needed: a fact", "estimated": False},
    # It stands along the pit lane, 199 m by 21 m.
    "pit_buildings": [{"way": 66965963, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # OpenStreetMap's name.
    "pit_lane": {"ways": [128495983], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
