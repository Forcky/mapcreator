"""Reims, France (OSM way 74531759, D 27): the lap of 1952, on public roads.

It's driven clockwise: from the pits along the D 27, by the D 26 round Gueux to La Garenne, and down the N 31 to the
hairpin at Thillois. The published lap is 7.152 km (Wikipedia). The 8.3 km lap from 1953 isn't built: part of its
road is gone.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Reims: the lap of 1952", "source": "Wikipedia", "licence": "none needed: a fact",
             "estimated": False},
    # By the old pits and grandstands, which still stand.
    "start_line": {"line": [[3.9306717, 49.2538993], [3.9306136, 49.2539809]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 8, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "pit_lane": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # At La Garenne today's D 26 dips into a cutting and passes under the N 31. The old crossroads was level with the
    # fields, so the road goes straight from one side to the other.
    "raised_since": [{"line": [[3.9187204, 49.2651011], [3.9208421, 49.2678812]],
                      "source": "The 1 m heights either side", "licence": "Licence Ouverte 2.0", "estimated": True}],
}

# Three corners that have made way for roundabouts: on to the D 26, on to the N 31 at La Garenne, and the hairpin
# at Thillois. They're drawn where the roads' lines meet. How tight they were is our estimate.
JOINS = {
    **OSM,
    "ways": [
        {"way": 745317591, "nodes": [
            (2444397344, 3.9241697, 49.252016), (74531759101, 3.9239518, 49.2519604),
            (74531759102, 3.9237231, 49.251922), (74531759103, 3.9234875, 49.2518999),
            (74531759104, 3.923249, 49.2518934), (74531759105, 3.9230115, 49.2519018),
            (2444397343, 3.922779, 49.2519241)]},
        {"way": 745317592, "nodes": [
            (617072977, 3.9186524, 49.2649788), (74531759201, 3.9188241, 49.2652582),
            (74531759202, 3.9189953, 49.2655368), (74531759203, 3.9191665, 49.2658153),
            (74531759204, 3.9193378, 49.2660939), (74531759205, 3.919509, 49.2663725),
            (74531759206, 3.9196802, 49.2666511), (74531759207, 3.9198515, 49.2669296),
            (74531759208, 3.9200227, 49.2672082), (74531759209, 3.920194, 49.2674868),
            (74531759210, 3.9203652, 49.2677653), (74531759211, 3.920399, 49.267807),
            (74531759212, 3.9204453, 49.2678432), (74531759213, 3.9205022, 49.2678722),
            (74531759214, 3.920567, 49.2678929), (74531759215, 3.920637, 49.2679042),
            (74531759216, 3.9207091, 49.2679057), (74531759217, 3.92078, 49.2678973),
            (74531759218, 3.9211781, 49.2678215), (74531759219, 3.9215762, 49.2677456),
            (1984017592, 3.9219807, 49.2676724)]},
        {"way": 745317593, "nodes": [
            (9416864007, 3.948831, 49.260598), (74531759301, 3.9490855, 49.2605297),
            (74531759302, 3.9493351, 49.2604615), (74531759303, 3.9495847, 49.2603934),
            (74531759304, 3.9496336, 49.2603755), (74531759305, 3.9496751, 49.260351),
            (74531759306, 3.9497072, 49.2603209), (74531759307, 3.949728, 49.2602869),
            (74531759308, 3.9497366, 49.2602507), (74531759309, 3.9497326, 49.2602141),
            (74531759310, 3.9497161, 49.2601791), (74531759311, 3.9496881, 49.2601474),
            (74531759312, 3.9496498, 49.2601207), (74531759313, 3.9494214, 49.2599935),
            (1984017646, 3.949196, 49.259866)]},
    ],
    # The roundabout where the lap now goes straight on to the D 26, and its two arms along the lap.
    "gone": [74533796, 1021004428, 1021004429, 1021004430, 1021004431],
}
