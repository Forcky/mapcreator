"""Collie Motorplex, Western Australia (OSM way 89374807): the short circuit, and the long one its 2019 extension makes."""

REGULATIONS = "Supplementary regulations of the Vintage Sports Car Club of WA's 2023 Collie Coalfields 500"
OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Collie Motorplex", **OSM},
    # The regulations give the direction, anticlockwise, but not the line's place. Here it's across the straight in the
    # north-west, its left end first.
    "start_line": {"line": [[116.2435227, -33.4299379], [116.2434379, -33.4298826]],
                   "source": f"{REGULATIONS}; the place is a guess from OpenStreetMap", "licence": "ODbL 1.0",
                   "estimated": True},
    # The regulations' length for the long circuit is 2.55 km.
    "layouts": [{"way": 89374807, "key": "short", "name": "Short Circuit", **OSM},
                {"way": 733256017, "key": "long", "name": "Long Circuit", **OSM},
                {"way": 648612710, "key": "short_2", "name": "Short Circuit 2", **OSM}],
}
