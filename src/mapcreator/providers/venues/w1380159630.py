"""Circuit Italia, Balickera, north of Newcastle, New South Wales (OSM way 1380159630). It opened in June 2025.

OpenStreetMap's lap is 3.0 km and the published one 3.1 km, with fifteen turns in both."""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Circuit Italia", **OSM},
    "width": {"value_m": 12.0, "source": "\"predominantly 12m wide\": Speedcafe, on the asphalt being laid",
              "licence": "none needed: a fact", "estimated": False},
    # On the straight beside the car park OpenStreetMap maps; clockwise. No source we found says where the real one is.
    "start_line": {"line": [[151.8056984, -32.6808341], [151.8058248, -32.6808515]],
                   "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
