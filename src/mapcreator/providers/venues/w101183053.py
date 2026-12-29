"""Teretonga Park, Invercargill, New Zealand (OSM way 101183053).

It's driven anticlockwise (Toyota Racing New Zealand's track guide). The published lap is 2.62 km (the same guide),
and so is OpenStreetMap's.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Teretonga Park", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the row of garages.
    "start_line": {"line": [[168.2626469, -46.4423443], [168.2627751, -46.4423607]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    # The long building beside the pit lane, 49 m by 6 m.
    "pit_buildings": [{"way": 1517849532, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # OpenStreetMap doesn't say this is the pit lane: it leaves and joins the main straight, beside the garages.
    "pit_lane": {"ways": [677367490], **OSM},
}
