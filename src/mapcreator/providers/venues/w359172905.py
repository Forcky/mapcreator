"""TT Circuit Assen, Drenthe (OSM way 359172905): the motorcycles' Grand Prix circuit.

OpenStreetMap has it driven clockwise. The published lap is 4.542 km (Wikipedia); OpenStreetMap's comes to 4.55 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "TT Circuit Assen", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the pit lane.
    "start_line": {"line": [[6.5126373, 52.9527369], [6.5126403, 52.9528269]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap doesn't name it: a one-way road beside the start straight.
    "pit_lane": {"ways": [4715294], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
