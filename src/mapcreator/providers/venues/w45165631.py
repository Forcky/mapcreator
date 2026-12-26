"""Lakeside Park, Queensland (OSM way 45165631): the lap through the smoother of the two roads OpenStreetMap maps past the
infield, with the tighter one as its second layout."""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Lakeside Park", **OSM},
    # Mapped as raceways and not said to be the pit lane: they run beside the pit buildings, from the last corner to the
    # start of the straight.
    "pit_lane": {"ways": [1201216481, 1201216490], "source": "OpenStreetMap; that it's the pit lane is our reading",
                 "licence": "ODbL 1.0", "estimated": True},
    # The published lap is 2.41 km. "Bus Stop" is the name the circuit's chicane goes by.
    "layouts": [{"way": 45165631, "key": "main", "name": "Full Circuit", **OSM},
                {"way": 47089801, "key": "bus_stop", "name": "Bus Stop",
                 "source": "OpenStreetMap; the name is our reading", "licence": "ODbL 1.0", "estimated": True}],
}
