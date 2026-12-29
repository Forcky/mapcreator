"""Indianapolis Motor Speedway, Indiana (OSM way 588780271): the Grand Prix road course, with the oval's front straight
in it.

OpenStreetMap has it driven clockwise. The published lap is 3.925 km (Wikipedia); OpenStreetMap's comes to 3.91 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Indianapolis Motor Speedway: road course", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the Pagoda, where the line of bricks crosses the straight.
    "start_line": {"line": [[-86.2389051, 39.7931574], [-86.2387882, 39.7931587]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 14, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap's names, and the ways that join them.
    "pit_lane": {"ways": [317832622, 588780329, 1176980820, 588780283, 1176980819], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
