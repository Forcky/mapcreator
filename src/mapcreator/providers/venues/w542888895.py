"""The Bend Motorsport Park, South Australia, driven round the GT Circuit (OSM way 542888895)."""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}
OPERATOR = {"source": "OpenStreetMap; the names from the operator", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "The Bend Motorsport Park", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # The 300 m building along the pit lane, which OpenStreetMap doesn't name.
    "pit_buildings": [{"way": 814089393, "kind": "garages", **OSM}],
    # The rest of the venue's roads beside it, at the width the lap is built.
    "other_roads": {"width_m": 10.0, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # Published lengths: 7.77, 4.95 and 3.41 km. No published circuit is the GT with West Plus's loop.
    "layouts": [{"way": 542888895, "key": "gt", "name": "GT Circuit", **OPERATOR},
                {"way": 542888894, "key": "int", "name": "International Circuit", **OPERATOR},
                {"way": 1378241558, "key": "west", "name": "West Circuit", **OPERATOR},
                {"way": 1091735176, "built": False, **OPERATOR}],
    # Where the game's AI is held back, from the first point to the second, as driven: the International Circuit's
    # right-hander, 2.65 km round. 3 of 16 AI passes slid wide in it (in game, 26 Dec 2026).
    "ai_paces": [{"line": [[139.52017, -35.307391], [139.5201872, -35.3082595]], "pace": 0.92,
                  "source": "our own races against the game's AI", "licence": "none needed: our own", "estimated": True}],
}
