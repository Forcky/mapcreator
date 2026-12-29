"""Road Atlanta, Georgia (OSM way 9292566): the Grand Prix circuit, the motorcycles' and the short course.

It's driven clockwise, as its one-way pit lane is in OpenStreetMap. The published laps are 4.088 km and the
motorcycles' 4.104 (Wikipedia); OpenStreetMap's come to 4.09 and 4.15 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Road Atlanta", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the building OpenStreetMap calls "Media Center", by the pits. Where on the straight it is is our estimate.
    "start_line": {"line": [[-83.8144109, 34.1505278], [-83.8144668, 34.1504507]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap's name.
    "pit_lane": {"ways": [109915844], **OSM},
    # OpenStreetMap's names.
    "layouts": [{"way": 9292566, "key": "gp", "name": "Grand Prix", **OSM},
                {"way": 396643996, "key": "moto", "name": "Motorcycles", **OSM},
                {"way": 109915840, "key": "short", "name": "Short course", **OSM}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
