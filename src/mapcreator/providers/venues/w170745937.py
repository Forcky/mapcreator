"""Reid Park, Townsville, Queensland: the 2.86 km Townsville 500 lap, kept under way 170745937. More than half of it is a
road of its own through the park. The rest is Boundary Street and Charters Towers Road.

The walls and fences along the public roads go up for each event and come down again, so OpenStreetMap has none of them."""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    # The FIA's Appendix O asks at least this of a circuit cars race on. No source we may use gives the real width.
    "width": {"value_m": 12.0, "source": "Our estimate, from FIA Appendix O's least width for a circuit",
              "licence": "none needed: a fact", "estimated": True},
    # OpenStreetMap's streets meet at a point; the circuit's corners take in the whole junction.
    "least_radius": {"value_m": 16.0, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # Concrete walls with a debris fence stand along the whole lap for the race. How far from the road isn't published.
    "street_walls": {"straight_m": 2.5, "corner_m": 6.0, "source": "Our estimate", "licence": "none needed: our own",
                     "estimated": True},
    "name": {"value": "Reid Park Street Circuit", **OSM},
    # Across Boundary Street beside the pit lane, its left end first. The park's roads are one way, and give the lap's:
    # clockwise.
    "start_line": {"line": [[146.8113088, -19.272042], [146.8112904, -19.2719539]],
                   "source": "a guess from OpenStreetMap", "licence": "ODbL 1.0", "estimated": True},
}
