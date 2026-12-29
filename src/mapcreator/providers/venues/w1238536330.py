"""Las Vegas Strip Circuit, Nevada (OSM way 1238536330, Sands Avenue, and relation 16696508): the Grand Prix's street
circuit, down the Strip and round the Sphere.

OpenStreetMap has it driven anticlockwise. The published lap is 6.201 km (Wikipedia); OpenStreetMap's comes to 6.21
km. The walls, fences and stands go up for each event and come down again.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Las Vegas Strip Circuit", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # OpenStreetMap's start line. It has the finish line 92 m before it, and the builder makes one line of the two.
    "start_line": {"line": [[-115.1619232, 36.1093137], [-115.16184, 36.1092539]],
                   "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    "width": {"value_m": 14, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap's.
    "pit_lane": {"ways": [1223479152], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # Concrete walls with a debris fence stand along the whole lap for the race. How far from the road isn't published.
    "street_walls": {"straight_m": 2.0, "corner_m": 5.0, "source": "Our estimate", "licence": "none needed: our own",
                     "estimated": True},
}

# The three service roads round the Sphere, which no route is found on.
JOINS = {
    **OSM,
    "ways": [
        {"way": 1456078474, "nodes": [
            (12626696512, -115.1611853, 36.1191725), (13341705711, -115.1610652, 36.1192393),
            (13875610403, -115.1609534, 36.1193016), (12638889506, -115.1609218, 36.1193192),
            (12638889507, -115.1605614, 36.1196028), (12638889508, -115.1604001, 36.1197837),
            (12949325892, -115.1603002, 36.1199581), (12949325891, -115.1602819, 36.1199921),
            (12638889509, -115.1601987, 36.1201468), (12638889510, -115.1601417, 36.1203662),
            (12638889511, -115.1601122, 36.1206152), (12638889512, -115.1601131, 36.1207408)]},
        {"way": 1456078473, "nodes": [
            (12638889512, -115.1601131, 36.1207408), (12638889524, -115.1602507, 36.1207656),
            (12638889525, -115.1603927, 36.1207924), (13712353316, -115.1604773, 36.1208123),
            (13712353328, -115.1605177, 36.1208295), (12638889526, -115.1605654, 36.1208579),
            (12638889527, -115.1606121, 36.1208892), (12638889528, -115.160671, 36.1209393)]},
        {"way": 1364789152, "nodes": [
            (12638889528, -115.160671, 36.1209393), (13712353318, -115.1607007, 36.1209824),
            (13712353317, -115.1607216, 36.1210281), (13712353319, -115.1607394, 36.121078),
            (13712353315, -115.1607443, 36.121124), (12638889529, -115.1607461, 36.1211994),
            (13712353313, -115.160735, 36.1212621), (13712353314, -115.1607151, 36.1213259),
            (12638889530, -115.1606927, 36.1213767), (12638889521, -115.1606187, 36.1215084),
            (12638889522, -115.1604448, 36.121783), (13712353312, -115.1604279, 36.1218206),
            (12638889523, -115.1604184, 36.1218616), (12488446343, -115.1604095, 36.1221363),
            (13179859976, -115.1604071, 36.1221723), (12059212382, -115.1604062, 36.1222364)]},
    ],
}
