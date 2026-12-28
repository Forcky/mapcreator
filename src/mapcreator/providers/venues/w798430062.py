"""Adelaide International Raceway, Virginia, South Australia (OSM way 798430062). The road circuit takes in the north end
of the oval, the Bowl, and is raced clockwise."""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Adelaide International Raceway", **OSM},
    # OpenStreetMap says which way each road goes. The line is a guess at the middle of the main straight.
    "start_line": {"line": [[138.5655186, -34.6999545], [138.5654891, -34.699868]],
                   "source": "a guess from OpenStreetMap", "licence": "ODbL 1.0", "estimated": True},
    # The second is the pit lane's way out on to the straight, which has no name there.
    "pit_lane": {"ways": [798430063, 798430064], "source": "OpenStreetMap; that the exit is one is our reading",
                 "licence": "ODbL 1.0", "estimated": True},
    # The published short circuit is 1.77 km. This one is 1.82.
    "layouts": [{"way": 798430062, "key": "main", "name": "Full Circuit", **OSM},
                {"way": 603054313, "key": "short", "name": "Short Circuit",
                 "source": "OpenStreetMap; the name is our reading", "licence": "ODbL 1.0", "estimated": True}],
    # Where the game's AI is held back, from the first point to the second, as driven: the right-hander after the back
    # straight, which closes from 600 to 76 m. Without it 4 cars ran wide here in four races, and at 0.95 of the pace 6
    # did (in game, 27 Dec 2026), so it's held to the 0.86 that cured
    # McNamara Park's bend.
    "ai_paces": [{"line": [[138.5687808, -34.6975639], [138.5702771, -34.6979267]], "pace": 0.86,
                  "source": "our own races against the game's AI", "licence": "none needed: our own", "estimated": True}],
}
