"""Symmons Plains Raceway, Tasmania (OSM way 141008363)."""

NEWS = {"licence": "none needed: a fact", "estimated": True}
# Which of the mapped walls these are is inferred from their length, 988 m.
CONCRETE = {"kind": "concrete", "source": "speedcafe.com, 29 Mar 2016: about 1 km of concrete inside the circuit, from part "
                                          "way down the back straight round to Turn 2", **NEWS}

FACTS = {
    "name": {"value": "Symmons Plains Raceway", "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    # What the walls OpenStreetMap maps are made of, by way.
    "barrier_kinds": [
        {"way": 347401504, **CONCRETE},
        {"way": 386421382, **CONCRETE},
        {"way": 347401525, **CONCRETE},
        {"way": 347401524, **CONCRETE},
        # Outside Turn 2; the rest of this wall is assumed the same.
        {"way": 347401505, "kind": "rail", "source": "supercars.com, 22 May 2026; speedcafe.com, 10 Nov 2011", **NEWS},
    ],
    # At the exit of Turn 2. Its length isn't given, so it runs along the mapped wall as far as the footbridge.
    "debris_fences": [
        {"id": "turn2_exit", "source": "geobrugg.com: a debris fence at the exit of Turn 2 (2016); OpenStreetMap's wall",
         "licence": "ODbL 1.0", "estimated": True,
         "line": [
             [147.2505403, -41.6598117], [147.2514119, -41.6597835], [147.2516813, -41.6599319]]},
    ],
}
