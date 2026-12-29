"""Dijon-Prenois, France (OSM way 242987766, the Fouine straight): the Grand Prix circuit, with the short circuit as a
layout.

OpenStreetMap has it driven clockwise. The published laps are 3.801 and 3.289 km (Wikipedia); OpenStreetMap's come to
3.72 and 3.20 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Dijon-Prenois", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # The one of OpenStreetMap's two start and finish points that's beside the pits; the other is 270 m on.
    "start_line": {"line": [[4.8997642, 47.3648706], [4.8998582, 47.3648071]],
                   "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # It stands along the pit lane, 199 m by 28 m.
    "pit_buildings": [{"way": 158534143, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # OpenStreetMap tags them as a pit lane.
    "pit_lane": {"ways": [56051451, 1270593062], **OSM},
    # OpenStreetMap's name.
    "layouts": [{"way": 242987766, "key": "gp", "name": "Grand Prix", **OSM},
                {"way": 196639356, "key": "short", "name": "Petit Circuit", **OSM}],
    # The heights have a hole 4 m deep over the tunnel under the start straight.
    "straight_over": [{"line": [[4.8998666, 47.3648772], [4.9005559, 47.3653503]],
                       "source": "IGN's 1 m heights, and OpenStreetMap's tunnel",
                       "licence": "none needed: a fact", "estimated": False}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
