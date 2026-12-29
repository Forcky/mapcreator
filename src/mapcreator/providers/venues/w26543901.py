"""Nürburgring, Germany (OSM way 26543901, the link to the Nordschleife): the lap of the 24 hours' race, the Grand Prix
circuit without its first loop and then the Nordschleife.

OpenStreetMap has it driven clockwise. The published lap is 25.378 km (Wikipedia).
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Nürburgring: 24 hours circuit", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # OpenStreetMap's start and finish point.
    "start_line": {"line": [[6.9453454, 50.3339671], [6.9452453, 50.3340304]],
                   "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    "width": {"value_m": 12, "source": "OpenStreetMap: the gap between the grass it maps either side",
              "licence": "none needed: a fact", "estimated": True},
    # OpenStreetMap describes it as the pit building, 303 m by 30 m.
    "pit_buildings": [{"way": 32923562, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # The Grand Prix circuit's lane, and the way into it from the Nordschleife.
    "pit_lane": {"ways": [769107218, 30815119], **OSM},
    # The heights have a hole 3 m deep over the tunnel before the first corner.
    "straight_over": [{"line": [[6.9432373, 50.3326705], [6.9427023, 50.3323663]],
                       "source": "Rhineland-Palatinate's 1 m heights, and OpenStreetMap's tunnel",
                       "licence": "none needed: a fact", "estimated": False}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
