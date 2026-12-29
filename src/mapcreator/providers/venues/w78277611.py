"""New Hampshire Motor Speedway (OSM way 78277611): the road course, with part of the oval in it.

OpenStreetMap has it driven anticlockwise. The published lap is 2.575 km (Wikipedia); OpenStreetMap's comes to 2.57
km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "New Hampshire Motor Speedway: road course", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside Victory Lane, by the front straight. Where on it is our estimate.
    "start_line": {"line": [[-71.4619408, 43.3631298], [-71.4620581, 43.363158]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap's name.
    "pit_lane": {"ways": [78277613], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
