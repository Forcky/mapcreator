"""The Bend Motorsport Park, South Australia, driven round the North Circuit: the top of the West Plus Circuit, closed by
the short cut across it (OSM way 1091735175)."""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}
OPERATOR = {"source": "OpenStreetMap; the names from the operator", "licence": "ODbL 1.0", "estimated": False}
OURS = {"source": "Our estimate", "licence": "none needed: our own", "estimated": True}

FACTS = {
    "name": {"value": "The Bend Motorsport Park: North", "source": "The track's operator",
             "licence": "none needed: a fact", "estimated": False},
    # Published length: 1.34 km. OpenStreetMap's comes to 1.36 km.
    "layouts": [{"way": 1091735175, "key": "north", "name": "North Circuit", **OPERATOR}],
    "other_links": {"built": False, **OURS},
    # The rest of the venue's roads beside it, at the width the lap is built.
    "other_roads": {"width_m": 10.0, **OURS},
    # The main pit lane isn't on this lap's way round: it comes out further up the main straight.
    "pit_lane": {"built": False, **OURS},
    # On its one straight, the end of the West Circuit's main one. The driver's left comes first.
    "start_line": {"line": [[139.5114966, -35.3031474], [139.5116395, -35.3031543]], **OURS},
}
