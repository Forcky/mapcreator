"""Broadford, Victoria: the road circuit of the State Motorcycle Sports Complex (OSM way 345816065). Motorcycles race
here, not cars."""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Broadford Road Circuit", **OSM},
    # Across the straight beside the pit sheds, its left end first.
    "start_line": {"line": [[145.0821461, -37.2157273], [145.0822413, -37.2156791]],
                   "source": "a guess from OpenStreetMap", "licence": "ODbL 1.0", "estimated": True},
    "pit_lane": {"ways": [376319742, 376319745], "source": "OpenStreetMap; that it's the pit lane is our reading",
                 "licence": "ODbL 1.0", "estimated": True},
}
