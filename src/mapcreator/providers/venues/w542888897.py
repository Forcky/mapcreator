"""The Bend Motorsport Park, South Australia, driven round the West Circuit (OSM way 542888897)."""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}
OPERATOR = {"source": "OpenStreetMap; the names from the operator", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "The Bend Motorsport Park", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # The 300 m building along the pit lane, which OpenStreetMap doesn't name.
    "pit_buildings": [{"way": 814089393, "kind": "garages", **OSM}],
    # The rest of the venue's roads beside it, at the width the lap is built.
    "other_roads": {"width_m": 10.0, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # Published lengths: 3.41, 3.66 and 2.78 km. The Sprint's short cut is a service road in OpenStreetMap.
    "layouts": [{"way": 542888897, "key": "west", "name": "West Circuit", **OPERATOR},
                {"way": 1091735176, "key": "west_plus", "name": "West Plus Circuit", **OPERATOR},
                {"way": 1091735175, "key": "sprint", "name": "Sprint Circuit", **OPERATOR}],
}
