"""Pheasant Wood Circuit, Marulan, New South Wales (OSM way 1366734424).

OpenStreetMap's lap is 1.41 km and the published one 1.6 km (Auto Action, 21 June 2020), with nine corners in both."""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Pheasant Wood Circuit", **OSM},
    "width": {"value_m": 14.0, "source": "12 to 18 m wide, 14 m on average: Auto Action, 21 June 2020",
              "licence": "none needed: a fact", "estimated": False},
    # On the main straight; clockwise, as Auto Action says. Where on it isn't published.
    "start_line": {"line": [[149.9805551, -34.7586585], [149.9806892, -34.7587189]],
                   "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
