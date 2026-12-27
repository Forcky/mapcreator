"""The Bend Motorsport Park, South Australia, driven round the South West Circuit: the bottom of the West Circuit, closed
by the short cut across it (OSM way 1327036502)."""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}
OPERATOR = {"source": "OpenStreetMap; the names from the operator", "licence": "ODbL 1.0", "estimated": False}
OURS = {"source": "Our estimate", "licence": "none needed: our own", "estimated": True}

FACTS = {
    "name": {"value": "The Bend Motorsport Park: South West", "source": "The track's operator",
             "licence": "none needed: a fact", "estimated": False},
    "pit_buildings": [{"way": 814089393, "kind": "garages", **OSM}],
    # Published length: 1.81 km. OpenStreetMap's comes to 1.82 km.
    "layouts": [{"way": 1327036502, "key": "south_west", "name": "South West Circuit", **OPERATOR}],
    "other_links": {"built": False, **OURS},
    # The rest of the venue's roads beside it, at the width the lap is built.
    "other_roads": {"width_m": 10.0, **OURS},
    # The main pit lane isn't on this lap's way round: it comes out further up the main straight.
    "pit_lane": {"built": False, **OURS},
    # On the main straight, beside the middle of the main pit lane, which comes out past where this lap turns off. The
    # driver's left comes first.
    "start_line": {"line": [[139.5111034, -35.307745], [139.5112461, -35.3077533]], **OURS},
}
