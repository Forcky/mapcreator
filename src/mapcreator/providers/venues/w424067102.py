"""Manfeild: Circuit Chris Amon, Feilding, New Zealand (OSM way 424067102).

It's driven clockwise (Toyota Racing New Zealand's track guide).
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

# Read off the ground's fine relief, where the wall and the banks beside the lane show.
HEIGHTS = {"source": "New Zealand LiDAR 1m DEM (LINZ)", "licence": "CC BY 4.0", "estimated": True}

FACTS = {
    "name": {"value": "Manfeild: Circuit Chris Amon", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Across from the race control building (OSM way 278743377). The line is in front of the grid (BMW Race Series,
    # written driver briefing, October 2025).
    "start_line": {"line": [[175.5587613, -40.2358922], [175.5586989, -40.2359686]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    # The rows' spacing isn't known: it's the grid's usual one.
    "car_grid": {"pole": "right", "source": "BMW Race Series, written driver briefing, October 2025: right for a standing start",
                 "licence": "none needed: a fact", "estimated": True},
    # On the drivers' left, between the pit wall, 273 m long, and the garages. Where it leaves and joins the track is
    # an estimate.
    "pit_lane": {"ways": [9000424067102000], **HEIGHTS},
    "pit_wall": {"line": [[175.5573885, -40.235214], [175.5578587, -40.2354234], [175.5583121, -40.2356437],
                          [175.5587639, -40.2358636], [175.559216, -40.2360832], [175.5596687, -40.236302],
                          [175.5601222, -40.2365197]], **HEIGHTS},
    # The name is racingcircuits.info's.
    "layouts": [{"way": 424067102, "key": "main", "name": "Main circuit", **OSM},
                {"way": 348055800, "key": "intl", "name": "Full International Circuit", **OSM}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}

# The pit lane, which OpenStreetMap hasn't got.
JOINS = {
    **HEIGHTS,
    "beside": [
        {"way": 9000424067102000, "tags": {"name": "Pit lane", "oneway": "yes"}, "nodes": [
            (9000424067102001, 175.5553627, -40.2348989), (9000424067102002, 175.5556046, -40.2348987),
            (9000424067102003, 175.5558437, -40.2349111), (9000424067102004, 175.5560844, -40.2349355),
            (9000424067102005, 175.5563208, -40.2349625), (9000424067102006, 175.556557, -40.2349944),
            (9000424067102007, 175.5567904, -40.235031), (9000424067102008, 175.5570275, -40.2350699),
            (9000424067102009, 175.5572695, -40.2351332), (9000424067102010, 175.5574934, -40.2352135),
            (9000424067102011, 175.5577133, -40.235306), (9000424067102012, 175.557917, -40.2354001),
            (9000424067102013, 175.558122, -40.2354962), (9000424067102014, 175.5583238, -40.2355927),
            (9000424067102015, 175.5585256, -40.2356892), (9000424067102016, 175.5587273, -40.2357857),
            (9000424067102017, 175.5589291, -40.2358822), (9000424067102018, 175.5591308, -40.2359787),
            (9000424067102019, 175.5593326, -40.2360752), (9000424067102020, 175.5595344, -40.2361717),
            (9000424067102021, 175.5597361, -40.2362682), (9000424067102022, 175.5599379, -40.2363647),
            (9000424067102023, 175.5601397, -40.2364612), (9000424067102024, 175.5603405, -40.2365589),
            (9000424067102025, 175.5605392, -40.2366591), (9000424067102026, 175.5607365, -40.2367611),
            (9000424067102027, 175.5609329, -40.2368641), (9000424067102028, 175.5611278, -40.236969),
            (9000424067102029, 175.5613191, -40.2370784), (9000424067102030, 175.5615107, -40.2371968),
            (9000424067102031, 175.5616855, -40.2373302), (9000424067102032, 175.5618246, -40.2374871),
            (9000424067102033, 175.561892, -40.2376637),
        ]},
    ],
}
