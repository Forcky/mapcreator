"""Euromarque Motorsport Park, Ruapuna, Christchurch, New Zealand (OSM way 33795448): the Grand Prix circuit.

It's driven anticlockwise (Toyota Racing New Zealand). The published lap is 3.33 km (MotorSport New Zealand);
OpenStreetMap's comes to 3.28 km.
"""

# Read off the ground's fine relief, where the wall and the banks beside the lane show.
HEIGHTS = {"source": "New Zealand LiDAR 1m DEM (LINZ)", "licence": "CC BY 4.0", "estimated": True}

FACTS = {
    "name": {"value": "Euromarque Motorsport Park", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the long row of garages (OSM way 1302397266).
    "start_line": {"line": [[172.4819307, -43.531106], [172.4819975, -43.5310301]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    # The long building beside the pit lane, 125 m by 9 m.
    "pit_buildings": [{"way": 1302397266, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # On the drivers' right, between the pit wall, 165 m long, and the garages. Where it leaves and joins the track is
    # an estimate.
    "pit_lane": {"ways": [9000033795448000], **HEIGHTS},
    "pit_wall": {"line": [[172.4829399, -43.5313464], [172.482508, -43.5311477], [172.4820761, -43.5309491],
                          [172.4816443, -43.5307504], [172.4812124, -43.5305518]], **HEIGHTS},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}

# The pit lane, which OpenStreetMap hasn't got.
JOINS = {
    **HEIGHTS,
    "beside": [
        {"way": 9000033795448000, "tags": {"name": "Pit lane", "oneway": "yes"}, "nodes": [
            (9000033795448001, 172.4845641, -43.532289), (9000033795448002, 172.4843864, -43.5321594),
            (9000033795448003, 172.4841989, -43.5320382), (9000033795448004, 172.4840113, -43.5319172),
            (9000033795448005, 172.4838245, -43.5317952), (9000033795448006, 172.4836354, -43.5316758),
            (9000033795448007, 172.4834416, -43.5315617), (9000033795448008, 172.4832463, -43.5314494),
            (9000033795448009, 172.4830437, -43.5313455), (9000033795448010, 172.4828349, -43.5312484),
            (9000033795448011, 172.482626, -43.5311515), (9000033795448012, 172.4824171, -43.5310546),
            (9000033795448013, 172.4822081, -43.5309579), (9000033795448014, 172.481999, -43.5308612),
            (9000033795448015, 172.4817898, -43.5307647), (9000033795448016, 172.4815805, -43.5306683),
            (9000033795448017, 172.481371, -43.5305721), (9000033795448018, 172.4811605, -43.530477),
            (9000033795448019, 172.4809346, -43.5303995), (9000033795448020, 172.4807007, -43.530331),
            (9000033795448021, 172.4804657, -43.5302638), (9000033795448022, 172.4802256, -43.5302023),
            (9000033795448023, 172.479981, -43.530146),
        ]},
    ],
}
