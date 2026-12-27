"""The Bend Motorsport Park, South Australia, driven round the East Circuit: the GT Circuit's eastern half, closed by the
International Circuit's link and the short roads at its ends (OSM ways 1091735177 and 1091735178)."""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}
OPERATOR = {"source": "OpenStreetMap; the names from the operator", "licence": "ODbL 1.0", "estimated": False}
OURS = {"source": "Our estimate", "licence": "none needed: our own", "estimated": True}

FACTS = {
    "name": {"value": "The Bend Motorsport Park: East", "source": "The track's operator",
             "licence": "none needed: a fact", "estimated": False},
    # Published length: 3.93 km, clockwise. OpenStreetMap's comes to 3.91 km.
    "layouts": [{"way": 1091735177, "key": "east", "name": "East Circuit", **OPERATOR}],
    "other_links": {"built": False, **OURS},
    # The rest of the venue's roads beside it, at the width the lap is built.
    "other_roads": {"width_m": 10.0, **OURS},
    # The East Circuit has pits of its own (racingcircuits.info). OpenStreetMap has this as a raceway with no name: it
    # leaves at the southern hairpin, runs 15 m beside the straight after it and comes back at the straight's end.
    "pit_lane": {"ways": [1092252219], "source": "OpenStreetMap; that it's the pit lane is our reading of its shape",
                 "licence": "ODbL 1.0", "estimated": True},
    # Beside the middle of the pit lane. The driver's left comes first.
    "start_line": {"line": [[139.5178632, -35.3122247], [139.5178992, -35.3121113]], **OURS},
}
