"""Winton Motor Raceway, Victoria (OSM way 60238255).

OpenStreetMap has its sand traps, walls, pit lane, garages and race control. Its short circuit leaves out the main straight,
start line and pits, so it isn't built. No source we may use gives its width."""

REGULATIONS = "Supplementary regulations of the 2024 Winton 300, Victorian Motor Race Championship round 3"

FACTS = {
    "name": {"value": "Winton Motor Raceway", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # The regulations put the control line in front of the race control tower: here, across the straight at the middle of
    # that building (OSM way 244816304), its left end first.
    "start_line": {"line": [[146.0877788, -36.5197424], [146.0878769, -36.5196826]],
                   "source": f"{REGULATIONS}; the tower's place from OpenStreetMap", "licence": "ODbL 1.0",
                   "estimated": True},
    # Pole is on the drivers' left. The rows' spacing isn't known: it's the grid's usual one.
    "car_grid": {"pole": "left", "source": f"{REGULATIONS}; the spacing is Baskerville Raceway's",
                 "licence": "none needed: a fact", "estimated": True},
}
