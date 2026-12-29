"""Circuit Jules Tacheny, Mettet, Belgium (OSM way 178240082).

OpenStreetMap has it driven anticlockwise. The published lap is 2.28 km, and the road 12 m wide (the operator);
OpenStreetMap's comes to 2.27 km, or 2.29 the other way round one bend.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Circuit Jules Tacheny", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the building named for Jean D'Hollander (OSM way 178240084), which stands over the pit lane.
    "start_line": {"line": [[4.6513352, 50.3012188], [4.6512899, 50.3013041]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "The operator (mettet-xp.be)",
              "licence": "none needed: a fact", "estimated": False},
    # OpenStreetMap has two ways round one bend, each named for a rider. Which one a race takes isn't published.
    "layouts": [{"way": 178240082, "key": "main", "name": "By Richard Hubin's bend", **OSM},
                {"ways": [178240072, 178384348, 178384336], "key": "radigues", "name": "By Didier de Radiguès's bend", **OSM}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
