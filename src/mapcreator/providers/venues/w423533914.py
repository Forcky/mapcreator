"""McNamara Park, Mount Gambier, South Australia (OSM way 423533914). Motorcycles race here for the most part.

OpenStreetMap has no pit lane or barriers here."""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "McNamara Park", "source": "Published name", "licence": "none needed: a fact", "estimated": False},
    # Raced clockwise. The line is across the straight by the only building mapped beside the track, its left end first.
    "start_line": {"line": [[140.6493051, -37.8329048], [140.649299, -37.8328151]],
                   "source": "The direction is published; the place is a guess from OpenStreetMap",
                   "licence": "ODbL 1.0", "estimated": True},
    # A 1.8 km lap is published; OpenStreetMap has two links that make one.
    "layouts": [{"way": 423533914, "key": "main", "name": "Full Circuit", **OSM},
                {"way": 423533915, "key": "short", "name": "Short Circuit",
                 "source": "OpenStreetMap; the name is our reading", "licence": "ODbL 1.0", "estimated": True},
                {"way": 423533916, "key": "short_2", "name": "Short Circuit 2",
                 "source": "OpenStreetMap; the name is our reading", "licence": "ODbL 1.0", "estimated": True}],
    # Where the game's AI is held back, from the first point to the second, as driven: a left-hander that closes from 230
    # to 41 m downhill, just over a crest. 7 of 8 AI cars didn't finish for running off in it, and
    # all 8 do at this pace (in game, 27 Dec 2026).
    "ai_paces": [{"line": [[140.651853, -37.8323412], [140.6508128, -37.8321258]], "pace": 0.86,
                  "source": "our own races against the game's AI", "licence": "none needed: our own", "estimated": True}],
}
