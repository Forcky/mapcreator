"""Symmons Plains Raceway, Tasmania (OSM way 141008363)."""

FACTS = {
    "name": {"value": "Symmons Plains Raceway", "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    # Flag points 1 to 7 exist, 4 at the hairpin and 5 on the curve into the main straight (the Hobart Sporting Car
    # Club's Regularity Enduro manual, v7.2, 2025 draft). No source we may use shows where they stand. Each is taken to
    # belong to the corner of its number, given here by the corner's tightest place on OpenStreetMap's circuit.
    "marshal_posts": [
        {"number": n, "at": at, "on_road": True, "source": "OpenStreetMap; numbers from the Hobart Sporting Car Club",
         "licence": "ODbL 1.0", "estimated": True} for n, at in (
            ("1", [147.250159, -41.6585633]),
            ("2", [147.2499121, -41.6591693]),
            ("3", [147.2515623, -41.6596744]),
            ("4", [147.2568917, -41.6634278]),
            ("5", [147.2518103, -41.6587346]),
            ("6", [147.2516562, -41.6553718]),
            ("7", [147.2501032, -41.6555964]),
        )],
}
