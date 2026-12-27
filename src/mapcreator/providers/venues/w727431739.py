"""Norwell Motorplex, between Brisbane and the Gold Coast, Queensland (OSM way 727431739).

OpenStreetMap's longest lap is 1.81 km. A lap timing site gives 2.09 km for its own."""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Norwell Motorplex", **OSM},
    # On one of its two longest straights; clockwise. No source we found says where the real one is.
    "start_line": {"line": [[153.2957354, -27.748057], [153.2956356, -27.7480411]],
                   "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
