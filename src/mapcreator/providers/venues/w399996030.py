"""Circuit Zolder, Belgium (OSM way 399996030, Lucien Bianchi).

OpenStreetMap has it driven clockwise. The published lap is 4.010 km (Wikipedia); OpenStreetMap's comes to 4.00 km.
"""

FACTS = {
    "name": {"value": "Circuit Zolder", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside OpenStreetMap's "Start & Finish Loge" (way 317592313).
    "start_line": {"line": [[5.2568827, 50.9894631], [5.2568063, 50.9895392]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    # The long building beside the pit lane, 202 m by 15 m.
    "pit_buildings": [{"way": 317592312, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
