"""Circuit de Pau-Ville, France (OSM way 26179227, Avenue Napoléon Bonaparte): the street circuit of the Pau Grand Prix.

It's driven clockwise: the pit lane beside the start, a one-way road in OpenStreetMap, runs west. The published lap
is 2.760 km (Wikipedia); OpenStreetMap's comes to 2.79 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Circuit de Pau-Ville", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the pit lane.
    "start_line": {"line": [[-0.3653484, 43.2919783], [-0.3653855, 43.2920642]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 9, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap has the first piece as the pits of the circuit.
    "pit_lane": {"ways": [307503635, 1489978151, 708136309], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}

# The rest of the pit lane, which OpenStreetMap has as service roads.
JOINS = {
    **OSM,
    "beside": [
        {"way": 1489978151, "tags": {"name": "Pit lane", "oneway": "yes"}, "nodes": [
            (8643194590, -0.3653821, 43.2921081), (13657154825, -0.365453, 43.2920915),
            (9522158489, -0.3657888, 43.2920131), (3126848270, -0.3660584, 43.2919455),
            (9522158490, -0.3663663, 43.2918733), (3126848264, -0.3664953, 43.2918474),
            (3126848265, -0.3666944, 43.2918293), (13657154845, -0.3668233, 43.2918272),
            (3126848266, -0.3669414, 43.2918396), (13657154844, -0.3671347, 43.2918567),
            (3126848267, -0.3672957, 43.2918883)]},
        {"way": 708136309, "tags": {"name": "Pit lane", "oneway": "yes"}, "nodes": [
            (3126848267, -0.3672957, 43.2918883), (6654000429, -0.3677014, 43.2919961),
            (6654000430, -0.3679845, 43.2920592), (280826991, -0.3680981, 43.2920553)]},
    ],
}
