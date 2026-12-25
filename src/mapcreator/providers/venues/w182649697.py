"""Mallala Motorsport Park, South Australia (OSM way 182649697).

OpenStreetMap has no pit lane here, and no source we may use gives the grid's side or the road's width."""

REGULATIONS = "Supplementary regulations of the Sporting Car Club of South Australia's Mallala meetings"

FACTS = {
    "name": {"value": "Mallala Motorsport Park", "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    # The regulations give the direction, clockwise, but not the line's place. Here it's across the straight at the middle
    # of the longest building beside it (OSM way 182650169), its left end first.
    "start_line": {"line": [[138.5068182, -34.4153198], [138.50682, -34.4152297]],
                   "source": f"{REGULATIONS}; the place is a guess from OpenStreetMap", "licence": "ODbL 1.0",
                   "estimated": True},
}
