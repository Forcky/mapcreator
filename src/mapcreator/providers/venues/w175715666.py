"""Schleizer Dreieck, Germany (OSM way 175715666): the lap raced since 2004, much of it on public roads.

It's driven anticlockwise, and the published lap is 3.805 km, about 10 m wide (the town of Schleiz); OpenStreetMap's
comes to 3.81 km.
"""

FACTS = {
    "name": {"value": "Schleizer Dreieck", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the grandstand OpenStreetMap calls "Tribüne Buchhübel I", where the straight before it leaves room for a
    # grid.
    "start_line": {"line": [[11.8228951, 50.5645846], [11.8230075, 50.5646392]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 10, "source": "The town of Schleiz, on average",
              "licence": "none needed: a fact", "estimated": False},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
