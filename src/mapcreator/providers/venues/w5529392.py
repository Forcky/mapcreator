"""Portland International Raceway, Oregon (OSM way 5529392): with the chicane at the end of the front straight, and
without it.

It's driven clockwise. The published laps are 3.166 and 3.082 km (Wikipedia); OpenStreetMap's come to 3.16 and 3.09
km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Portland International Raceway", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the building OpenStreetMap calls "North Tower". Where on the straight it is is our estimate.
    "start_line": {"line": [[-122.6953564, 45.5951959], [-122.6953115, 45.5952803]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap's name.
    "pit_lane": {"ways": [118127468], **OSM},
    # Matched to the published laps by their lengths.
    "layouts": [{"way": 5529392, "key": "gp", "name": "With the chicane", **OSM},
                {"way": 1184207349, "key": "nochicane", "name": "Without the chicane", **OSM}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
