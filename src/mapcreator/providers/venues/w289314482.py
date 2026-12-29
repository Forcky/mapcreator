"""High Plains Raceway, Colorado (OSM way 289314482): the full course and the north course.

OpenStreetMap has it driven clockwise. The published laps are 2.55 and 1.86 miles, 4.104 and 2.993 km (the operator);
OpenStreetMap's come to 4.10 and 2.95 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "High Plains Raceway", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the long building by the pit lane. Where on the straight it is is our estimate.
    "start_line": {"line": [[-103.8932492, 39.7348887], [-103.893273, 39.7348005]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap's name.
    "pit_lane": {"ways": [289311751], **OSM},
    # Matched to the published laps by their lengths.
    "layouts": [{"way": 289314482, "key": "full", "name": "Full course", **OSM},
                {"way": 132189634, "key": "north", "name": "North course", **OSM}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
