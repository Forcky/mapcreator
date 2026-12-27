"""Calder Park Raceway, Victoria (OSM way 295452674), with the shorter laps OpenStreetMap's links make, and the 4.2 km one
that leaves it to go round the Thunderdome, clockwise, and comes back. The oval is as its own track has it (`w295452676`)."""

from mapcreator.providers.venues.w295452676 import FACTS as THUNDERDOME

READING = {"source": "OpenStreetMap; the name is our reading, from the published lengths", "licence": "ODbL 1.0",
           "estimated": True}

FACTS = {
    "name": {"value": "Calder Park Raceway", "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    # Published lengths: 2.28 km for the National Circuit, 1.609 for the Club Circuit.
    "layouts": [{"way": 295452674, "key": "main", "name": "Full Circuit", **READING},
                {"way": 295452675, "key": "national", "name": "National Circuit", **READING},
                {"way": 322950992, "key": "club", "name": "Club Circuit", **READING},
                {"ways": [405585803, 295452676, 45249213], "key": "oval", "name": "Road and Oval", **READING}],
    "ovals": [{"way": 295452676, "width_m": THUNDERDOME["width"]["value_m"], "banking": THUNDERDOME["banking"],
               **{k: THUNDERDOME["width"][k] for k in ("source", "licence", "estimated")}}],
    "barriers": THUNDERDOME["barriers"],
    "debris_fences": THUNDERDOME["debris_fences"],
}
