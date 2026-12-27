"""Bryant Park, Haunted Hills, near Morwell, Victoria (OSM way 146321747): the Gippsland Car Club's hillclimb, a loop of
1.39 km up and down the hill, run clockwise in 2026 (the club's supplementary regulations for 22 February 2026).

It's a loop, so it's built as a circuit. Where the club's start and finish lines are isn't published."""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Bryant Park", **OSM},
    # On the straight beside the paddock; clockwise.
    "start_line": {"line": [[146.3128189, -38.1925757], [146.312933, -38.1925787]],
                   "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
