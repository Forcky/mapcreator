"""Lime Rock Park, Connecticut (OSM way 293189369, Sam Posey Straight): the classic lap, and one by each chicane.

OpenStreetMap has it driven clockwise. The published lap is 2.37 to 2.46 km (Wikipedia gives three lengths);
OpenStreetMap's comes to 2.37 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Lime Rock Park", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the tower.
    "start_line": {"line": [[-73.3809946, 41.9286439], [-73.3810437, 41.9285616]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 11, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap's name.
    "pit_lane": {"ways": [35341695], **OSM},
    # OpenStreetMap's names.
    "layouts": [{"way": 293189369, "key": "classic", "name": "Classic", **OSM},
                {"way": 432403007, "key": "south", "name": "South chicane", **OSM},
                {"way": 293189362, "key": "west", "name": "West Bend chicane", **OSM}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
