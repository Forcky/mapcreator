"""Pirita-Kose-Kloostrimetsa, Tallinn, Estonia (OSM way 129226643, Kloostrimetsa tee): the street circuit raced until
2006.

OpenStreetMap's arrows on the bend at Kose and on the pit lane have it driven anticlockwise. The published lap, from
1965 on, is 6.026 km (Wikipedia).
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Pirita-Kose-Kloostrimetsa", "source": "Wikipedia", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the pits OpenStreetMap has. Where on that straight it is is our estimate.
    "start_line": {"line": [[24.8418146, 59.4597333], [24.8417761, 59.4596454]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 9, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "pit_lane": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # The heights drop to the river before the mapped end of Pirita tee's bridge.
    "straight_over": [{"line": [[24.832754, 59.4663577], [24.8309215, 59.4654242]],
                       "source": "Estonia's 1 m heights, and OpenStreetMap's bridge", "licence": "none needed: a fact",
                       "estimated": False}],
}

# The bend from Pirita tee into Rummu tee, straight across the crossroads, as a closed road lets it go.
JOINS = {
    **OSM,
    "ways": [
        {"way": 1292266431, "nodes": [
            (11796463, 24.8281611, 59.4640439), (129226643101, 24.8279862, 59.4639379),
            (129226643102, 24.8278504, 59.4638037), (129226643103, 24.8277562, 59.4636506),
            (129226643104, 24.8277063, 59.4634876), (129226643105, 24.8277033, 59.4633242),
            (129226643106, 24.8277498, 59.4631695), (129226643107, 24.8278482, 59.4630327),
            (129226643108, 24.8280014, 59.4629231), (7876517467, 24.8282117, 59.46285)]},
    ],
}
