"""Detroit Grand Prix, Michigan (OSM way 107561927, Franklin Street, and relation 17665938): the downtown street circuit
since 2023, round the Renaissance Center.

OpenStreetMap has it driven anticlockwise. The published lap is 2.647 km (Wikipedia); OpenStreetMap's comes to 2.69
km. The walls, fences and stands go up for each event and come down again.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Detroit Grand Prix", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # OpenStreetMap's start and finish point, on Franklin Street.
    "start_line": {"line": [[-83.0355547, 42.3309847], [-83.0354933, 42.3309071]],
                   "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap's name.
    "pit_lane": {"ways": [1288811774], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # Concrete walls with a debris fence stand along the whole lap for the race. How far from the road isn't published.
    "street_walls": {"straight_m": 2.0, "corner_m": 5.0, "source": "Our estimate", "licence": "none needed: our own",
                     "estimated": True},
}
