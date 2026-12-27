"""Gnoo Blas, Orange, New South Wales: the 6.03 km (3.75 mile) lap of public roads raced on from 1953 to 1961, kept under
way 1526686533, Huntley Road.

The roads are as they are now: Forest Road has a divided stretch, and Brandy and Windsock Corners have moved by a few
metres (Old Bike Australasia, "The Twin Cold Shoulders")."""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "width": {"value_m": 8.0, "source": "Our estimate: two lanes and a sealed edge", "licence": "none needed: our own",
              "estimated": True},
    # OpenStreetMap's streets meet at a point; the circuit's corners take in the whole junction.
    "least_radius": {"value_m": 14.0, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "name": {"value": "Gnoo Blas", "source": "Old Bike Australasia", "licence": "none needed: a fact", "estimated": False},
    # On Huntley Road south of Speet's Bend, which led back to the start; clockwise (Old Bike Australasia).
    "start_line": {"line": [[149.1023481, -33.310999], [149.1022622, -33.3110004]],
                   "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
