"""Wanneroo Raceway, Western Australia (OSM way 44192005), formerly Barbagallo Raceway: the long circuit, with the short
one OpenStreetMap's link makes of it."""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}
BRIEFING = "WA Sporting Car Club, drivers' briefing for round 1 of its 2026 championship"

FACTS = {
    "name": {"value": "Wanneroo Raceway", **OSM},
    # Pole is on the drivers' right. The rows' spacing isn't known: it's the grid's usual one.
    "car_grid": {"pole": "right", "source": f"{BRIEFING}; the spacing is Baskerville Raceway's",
                 "licence": "none needed: a fact", "estimated": True},
    # Published lengths: 2.415 and 1.76 km.
    "layouts": [{"way": 44192005, "key": "long", "name": "Long Circuit", **OSM},
                {"way": 44192118, "key": "short", "name": "Short Circuit", **OSM}],
    # Where the game's AI is held back, from the first point to the second, as driven. This bend closes from 280 to 57 m
    # downhill, and 13 of 16 AI passes ran on to the grass in it (in game, 25 Dec 2026; docs/known-issues.md).
    "ai_paces": [{"line": [[115.79391, -31.6649908], [115.7946199, -31.6658062]], "pace": 0.88,
                  "source": "our own races against the game's AI", "licence": "none needed: our own", "estimated": True}],
}
