"""Nürburgring, Germany (OSM way 27852990): the Grand Prix circuit, with the Sprint circuit as a layout. The
Nordschleife, and the 24 hours' lap that joins the two, are tracks of their own.

OpenStreetMap has it driven clockwise. The published laps are 5.148 and 3.629 km (the operator; Wikipedia);
OpenStreetMap's come to 5.12 and 3.60 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Nürburgring: Grand Prix circuit", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # OpenStreetMap's start and finish point.
    "start_line": {"line": [[6.9453454, 50.3339671], [6.9452453, 50.3340304]],
                   "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    "width": {"value_m": 12, "source": "OpenStreetMap: the gap between the grass it maps either side",
              "licence": "none needed: a fact", "estimated": True},
    # OpenStreetMap describes it as the pit building, 303 m by 30 m.
    "pit_buildings": [{"way": 32923562, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # The Grand Prix circuit's lane. OpenStreetMap has the 24 hours' and the Nordschleife's by the same name.
    "pit_lane": {"ways": [30815119], **OSM},
    # OpenStreetMap's name.
    "layouts": [{"way": 27852990, "key": "gp", "name": "Grand Prix", **OSM},
                {"way": 1149161209, "key": "sprint", "name": "Sprint", **OSM}],
    # The heights have a hole 3 m deep over the tunnel before the first corner.
    "straight_over": [{"line": [[6.9432373, 50.3326705], [6.9427023, 50.3323663]],
                       "source": "Rhineland-Palatinate's 1 m heights, and OpenStreetMap's tunnel",
                       "licence": "none needed: a fact", "estimated": False}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
