"""Calder Park Raceway, Victoria (OSM way 295452674), with the shorter laps OpenStreetMap's links make.

The 4.2 km lap that takes in the Thunderdome isn't built: the oval is banked at 24 degrees, and a road here tilts no more
than about 10 (`core.section`), so it would come out nearly flat."""

READING = {"source": "OpenStreetMap; the name is our reading, from the published lengths", "licence": "ODbL 1.0",
           "estimated": True}

FACTS = {
    "name": {"value": "Calder Park Raceway", "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    # Published lengths: 2.28 km for the National Circuit, 1.609 for the Club Circuit.
    "layouts": [{"way": 295452674, "key": "main", "name": "Full Circuit", **READING},
                {"way": 295452675, "key": "national", "name": "National Circuit", **READING},
                {"way": 322950992, "key": "club", "name": "Club Circuit", **READING},
                {"way": 295452676, "built": False, **READING}],
}
