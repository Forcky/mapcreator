"""Phillip Island Grand Prix Circuit, Victoria (OSM way 43598473).

OpenStreetMap has its sand traps, walls, pit lane and buildings. No source we may use gives its width, the start line's
place or the side pole starts from."""

FACTS = {
    "name": {"value": "Phillip Island Grand Prix Circuit", "source": "The track's operator",
             "licence": "none needed: a fact", "estimated": False},
    # Across the straight beside the race control building (OSM way 43598517), its left end first.
    "start_line": {"line": [[145.2321632, -38.5025905], [145.2320437, -38.5026223]],
                   "source": "Our estimate: beside race control, as OpenStreetMap maps it", "licence": "ODbL 1.0",
                   "estimated": True},
    # What OpenStreetMap calls the pit buildings, along the pit lane.
    "pit_buildings": [{"way": 43598497, "kind": "garages", "source": "OpenStreetMap", "licence": "ODbL 1.0",
                       "estimated": False}],
}
