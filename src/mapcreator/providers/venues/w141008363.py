"""Symmons Plains Raceway, Tasmania (OSM way 141008363)."""

# The finding of 2010 describes the track: only its facts are used.
CORONER = {"source": "Coroner's Court of Tasmania, a finding of 2010, sections 13.5 to 13.12",
           "licence": "none needed: a fact"}
NEWS = {"licence": "none needed: a fact", "estimated": True}
# Which of the mapped walls these are is inferred from their length, 988 m.
CONCRETE = {"kind": "concrete", "source": "speedcafe.com, 29 Mar 2016: about 1 km of concrete inside the circuit, from "
                                          "part way down the back straight round to Turn 2", **NEWS}
# Photos of the hairpin, looked at but not measured and no part of the track.
PHOTOS = {"source": "photos shown by someone who knows the track", "licence": "none needed: a fact", "estimated": True}

FACTS = {
    "name": {"value": "Symmons Plains Raceway", "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    # Where the pit lane OSM maps (way 87207952), at its built width, opens off the outside of the road, 10 m wide: worked
    # out from those, not measured.
    "edge_gaps": [{"lonlat": [[147.2503533, -41.6554221], [147.2501193, -41.6555383]], "note": "pit entry",
                   "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": True},
                  {"lonlat": [[147.2498544, -41.6590997], [147.2498884, -41.6592347]], "note": "pit exit",
                   "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": True}],
    # Square across the road from the middle of the control tower, the building OpenStreetMap maps just south of the
    # garages (way 1388501960; theLIST's Building Points say it's for observation). The driver's left first, 10 m wide.
    "start_line": {"line": [[147.2500118, -41.6575477], [147.2498941, -41.6575651]],
                   "source": "someone who knows the track: directly outside the control tower; the tower's place from "
                             "OpenStreetMap", "licence": "ODbL 1.0", "estimated": True},
    # OSM's way named "Pit Garages", and the control tower.
    "pit_buildings": [{"way": 347401152, "kind": "garages", "source": "OpenStreetMap", "licence": "ODbL 1.0",
                       "estimated": False},
                      {"way": 1388501960, "kind": "tower", "source": "OpenStreetMap; its use from theLIST Building Points "
                                                                     "and someone who knows the track",
                       "licence": "ODbL 1.0", "estimated": True}],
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
    # Its turns go by number, but for the hairpin, turn 4. They're placed as the flag points above are.
    "corner_names": [
        {"name": name, "at": at, "source": "OpenStreetMap; numbers from supercars.com and the Hobart Sporting Car Club",
         "licence": "ODbL 1.0", "estimated": True} for name, at in (
            ("Turn 1", [147.250159, -41.6585633]),
            ("Turn 2", [147.2499121, -41.6591693]),
            ("Turn 3", [147.2515623, -41.6596744]),
            ("The Hairpin", [147.2568917, -41.6634278]),
            ("Turn 5", [147.2518103, -41.6587346]),
            ("Turn 6", [147.2516562, -41.6553718]),
            ("Turn 7", [147.2501032, -41.6555964]),
        )],
    # The bus stop, just after Turn 2, is the motorcycles' way round. It's 10 m wide between its two corners, and about
    # 8 m at its narrowest just past the second, which isn't built.
    "layouts": [{"way": 141008363, "key": "cars", "name": "Car circuit", "estimated": False, **CORONER},
                {"way": 219074167, "key": "bus_stop", "name": "Bus stop circuit", "width_m": 10.0, "estimated": False,
                 **CORONER}],
    # The hairpin's tarmac runs out to the trap behind it (OSM way 347401264). No open source gives its shape, so it's
    # worked out from the two (`core.race.run_off`).
    "sealed_run_off": [{"to_area": 347401264, "source": "supercars.com, 6 April 2017: the hairpin's tarmac run-off was "
                                                        "extended", "licence": "none needed: a fact", "estimated": True}],
    # The hairpin, at its tightest place on OpenStreetMap's circuit: a wall or rail runs round the outside of the way out,
    # and the inside is too steep at its edge to cut (`inside_lips`). Remembered, not measured.
    "no_ripple_strips": [{"at": [147.2568917, -41.6634278], "source": "recollection of someone who knows the track",
                          "licence": "none needed: a fact", "estimated": True}],
    # The edge of the seal turns up steeply to the grass all along the hairpin's inside, enough to throw a car's inside
    # wheels up. Where it starts and stops, and its shape (`core.race.lips`), are judged by eye from photos.
    "inside_lips": [{"at": [147.2568917, -41.6634278], "before_m": 24.0, "after_m": 36.0,
                     "source": "someone who knows the track, and photos they showed", "licence": "none needed: a fact",
                     "estimated": True}],
    # White rail stands close round the outside of the hairpin's way out. How far from the edge line, and where it ends,
    # are judged by eye from photos.
    "roadside_barriers": [{"id": "hairpin_exit", "at": [147.2568917, -41.6634278], "before_m": 0.0, "after_m": 72.0,
                           "from_edge_m": 1.5, "kind": "rail", "paint": "white", **PHOTOS}],
    # What the walls OpenStreetMap maps are made of, by way.
    "barrier_kinds": [
        {"way": 347401504, **CONCRETE},
        {"way": 386421382, **CONCRETE},
        {"way": 347401525, **CONCRETE},
        {"way": 347401524, **CONCRETE},
        # Between the two straights, up to the hairpin.
        {"way": 386421357, "kind": "rail", "paint": "white", **PHOTOS},
        # Outside Turn 2; the rest of this wall is assumed the same.
        {"way": 347401505, "kind": "rail", "source": "supercars.com, 22 May 2026; speedcafe.com, 10 Nov 2011", **NEWS},
    ],
    # At the exit of Turn 2. Its length isn't given, so it runs along the mapped wall as far as the footbridge.
    "debris_fences": [
        {"id": "turn2_exit", "source": "geobrugg.com (2016: at the exit of Turn 2); OpenStreetMap's wall",
         "licence": "ODbL 1.0", "estimated": True,
         "line": [
             [147.2505403, -41.6598117], [147.2514119, -41.6597835], [147.2516813, -41.6599319]]},
    ],
}
