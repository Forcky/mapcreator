"""Calder Park Raceway, Victoria (OSM way 295452674), with the shorter laps OpenStreetMap's links make, and the one that
takes in the Thunderdome.

The oval's real banking is steeper than a road here may be (`core.section`'s most camber), so it's built flatter."""

READING = {"source": "OpenStreetMap; the name is our reading, from the published lengths", "licence": "ODbL 1.0",
           "estimated": True}

FACTS = {
    "name": {"value": "Calder Park Raceway", "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    # Published lengths: 2.28 km for the National Circuit, 1.609 for the Club Circuit.
    "layouts": [{"way": 295452674, "key": "main", "name": "Full Circuit", **READING},
                {"way": 295452675, "key": "national", "name": "National Circuit", **READING},
                {"way": 322950992, "key": "club", "name": "Club Circuit", **READING},
                {"way": 295452676, "key": "combined", "name": "Road and Oval", **READING}],
}
