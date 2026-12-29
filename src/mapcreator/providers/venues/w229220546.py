"""Ring Knutstorp, Sweden (OSM way 229220546).

It's driven clockwise: that way round, the first corner has two apexes and the lap goes up a sharp left-hander, as
racingcircuits.info describes them. The published lap is 2.079 km (Wikipedia); OpenStreetMap's comes to 2.06 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Ring Knutstorp", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the pit lane.
    "start_line": {"line": [[13.1134965, 55.9871902], [13.1135855, 55.9872652]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    # The rows' spacing isn't known: it's the grid's usual one.
    "car_grid": {"pole": "right", "source": "The organiser of a race there in 2020: pole is on the right",
                 "licence": "none needed: a fact", "estimated": True},
    # The only raceway beside the start straight; that it's the pit lane is our reading.
    "pit_lane": {"ways": [401177312], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
