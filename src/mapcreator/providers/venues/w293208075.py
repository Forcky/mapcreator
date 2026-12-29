"""Watkins Glen International, New York (OSM way 293208075): the long course and the short one, both by the Inner Loop.

OpenStreetMap has it driven clockwise. The published laps are 5.552 and 3.943 km (Wikipedia); OpenStreetMap's come to
5.47 and 3.93 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Watkins Glen International", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the long building along the pits. Where on the straight it is is our estimate.
    "start_line": {"line": [[-76.9288989, 42.3409269], [-76.9287776, 42.3409212]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap's name.
    "pit_lane": {"ways": [50289311, 20164027], **OSM},
    # OpenStreetMap's names.
    "layouts": [{"way": 293208075, "key": "long", "name": "Long course", **OSM},
                {"way": 293208060, "key": "short", "name": "Short course", **OSM}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # The heights have a hole 6 m deep over the tunnel before the last turn.
    "straight_over": [{"line": [[-76.9243825, 42.3350375], [-76.924482, 42.3353807]],
                       "source": "The USGS's 1 m heights", "licence": "none needed: a fact", "estimated": False}],
}
