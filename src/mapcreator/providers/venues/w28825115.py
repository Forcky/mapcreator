"""Thunderhill Raceway Park, California (OSM way 28825115): the East circuit, and the lap by the hill's bypass.

OpenStreetMap has it driven anticlockwise. The published lap is 4.612 km (Wikipedia); OpenStreetMap's comes to 4.60
km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Thunderhill Raceway Park: East", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the clubhouse, by the pit lane. Where on the straight it is is our estimate.
    "start_line": {"line": [[-122.33112, 39.5384523], [-122.3312365, 39.5384517]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap's name.
    "pit_lane": {"ways": [44958769], **OSM},
    # OpenStreetMap calls the link "Hill Bypass".
    "layouts": [{"way": 28825115, "key": "east", "name": "East", **OSM},
                {"way": 1538451376, "key": "bypass", "name": "East by the bypass", **OSM}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
