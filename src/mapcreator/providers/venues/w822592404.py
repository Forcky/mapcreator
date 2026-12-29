"""Red Bull Ring, Spielberg, Austria (OSM way 822592404): the Grand Prix circuit, with the motorcycles' chicane and the
short Südschleife as layouts.

OpenStreetMap has it driven clockwise. The published laps are 4.326, 4.348 and 2.336 km (the FIA's circuit map, 2025;
Wikipedia); OpenStreetMap's come to 4.30, 4.33 and 2.33 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Red Bull Ring", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the pit building. The run from pole to where the cars brake for the first corner, 243 m
    # (Formula 1, before the 2026 Austrian Grand Prix), fits it.
    "start_line": {"line": [[14.7652785, 47.2199829], [14.765244, 47.2200699]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "MotoGP's page for the circuit",
              "licence": "none needed: a fact", "estimated": False},
    # OpenStreetMap calls it "Box".
    "pit_buildings": [{"way": 118364939, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # OpenStreetMap's names.
    "layouts": [{"way": 822592404, "key": "gp", "name": "Grand Prix", **OSM},
                {"way": 1077423714, "key": "motogp", "name": "MotoGP chicane", **OSM},
                {"way": 84416610, "key": "sued", "name": "Südschleife", **OSM}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
