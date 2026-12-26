"""Mount Panorama, Bathurst, New South Wales: a circuit on public roads (OSM relation 6942508, kept under way 30111085,
Mountain Straight).

OpenStreetMap has its walls, sand traps, marshal posts, pits and grandstands. The road's width isn't here because no source
we may use gives it: over the mountain it's what the mapped walls leave (`core.between_walls`)."""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

# The walls OpenStreetMap maps beside the road without saying what they're made of.
WALLS = (
    80890301, 132060920, 132060921, 132060922, 132060923, 132060925, 132060926, 132060927, 132060928, 132060929,
    132060930, 132060931, 132060932, 132060933, 132060934, 132060935, 132060936, 132060937, 132060938, 132060940,
    132060941, 132060942, 132060944, 132060945, 132060946, 132060948, 132060949, 132060950, 132060951, 132060952,
    132060953, 132060954, 132060956, 132060957, 132060958, 132060959, 132060960, 132060961, 132060962, 132060963,
    132060964, 132060965, 132060966, 132060968, 132060969, 132060970, 132060971, 132060972, 132060973, 132060975,
    132060976, 132060977, 132060978, 132060979, 132060980, 132060981, 132060982, 132060983, 132060984, 132060986,
    132060987, 132060988, 132060990, 132060991, 132060992, 132060993, 132068210, 132068211, 132068215)

FACTS = {
    "name": {"value": "Mount Panorama", "source": "Bathurst Regional Council", "licence": "none needed: a fact",
             "estimated": False},
    # OpenStreetMap's "Start Line" (node 3890232203), drawn square across the road, its left end first: the lap runs
    # anticlockwise, as the Bathurst 6 Hour's 2026 supplementary regulations say. The finish line is another, about 150 m
    # before it (node 4438410439). The game has one line for both.
    "start_line": {"line": [[149.5582313, -33.4393115], [149.5582517, -33.4392138]], **OSM},
    # Where the game's AI is held back, from the first point to the second, as driven: about 3.2 and 3.7 km round,
    # where the road falls away in a bend. The grip allows it 0.78 and 0.80 of its pace there, for a moment too short for
    # the usual hint (`ai_line.BEND_MIN_S`), and there are walls at the edge: one of 8 cars hit the second's (in game,
    # 26 Dec 2026).
    "ai_paces": [{"line": line, "pace": pace, "source": "our own races against the game's AI",
                  "licence": "none needed: our own", "estimated": True}
                 for line, pace in (([[149.5512709, -33.4557242], [149.5516974, -33.455764]], 0.78),
                                    ([[149.5559697, -33.4576792], [149.5561423, -33.4579278]], 0.8))],
    # The long building beside the pit lane, which has no name there. Its bays' width is estimated.
    "pit_buildings": [{"way": 80890302, "kind": "garages", "source": "Our reading of OpenStreetMap",
                       "licence": "ODbL 1.0", "estimated": True}],
    "barrier_kinds": [{"way": way, "kind": "concrete", "source": "Our estimate: OpenStreetMap says only that it's a wall",
                       "licence": "none needed: our own", "estimated": True} for way in WALLS],
}
