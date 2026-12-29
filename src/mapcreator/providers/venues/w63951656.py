"""Circuit de Nevers Magny-Cours, France (OSM way 63951656): the Grand Prix circuit.

It's driven clockwise, and the published lap is 4.411 km (24H Series); OpenStreetMap's comes to 4.45 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Circuit de Nevers Magny-Cours", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the pits: OpenStreetMap numbers their stands, and this is number 3.
    "start_line": {"line": [[3.1629653, 46.8637316], [3.1630474, 46.8636613]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap's name.
    "pit_lane": {"ways": [195975305], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
