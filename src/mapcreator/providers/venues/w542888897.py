"""The Bend Motorsport Park, South Australia, driven round the West Circuit (OSM way 542888897)."""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}
OPERATOR = {"source": "OpenStreetMap; the names from the operator", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "The Bend Motorsport Park", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # The 300 m building along the pit lane, which OpenStreetMap doesn't name.
    "pit_buildings": [{"way": 814089393, "kind": "garages", **OSM}],
    # Published lengths: 3.41 and 3.66 km.
    "layouts": [{"way": 542888897, "key": "west", "name": "West Circuit", **OPERATOR},
                {"way": 1091735176, "key": "west_plus", "name": "West Plus Circuit", **OPERATOR}],
}
