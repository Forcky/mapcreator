"""Adelaide Parklands, South Australia: the 3.22 km Adelaide 500 lap (OSM relation 3121459, kept under way 405395973, the
pit straight). Two thirds of it is public roads, and the rest a road of its own through Victoria Park.

The walls, fences and stands go up for each event and come down again, so OpenStreetMap has none of them."""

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
    "name": {"value": "Adelaide Parklands Circuit", **OSM},
    # Across the pit straight halfway along the pit lane, its left end first. The lap goes the way the relation has it,
    # clockwise.
    "start_line": {"line": [[138.6202117, -34.9301398], [138.6202992, -34.9300858]],
                   "source": "a guess from OpenStreetMap", "licence": "ODbL 1.0", "estimated": True},
    # A lap round the end of Victoria Park, which nobody races.
    "layouts": [{"way": 246082244, "built": False, **OSM}],
}

# The way from Flinders Street into Hutt Street, which OpenStreetMap maps as a cycleway, as the relation leaves it out.
JOINS = {
    **OSM,
    "ways": [
        {"way": 567979078, "nodes": [
            (29747279, 138.611959, -34.9265583), (5465679727, 138.6120462, -34.9264561),
            (5465679728, 138.6120865, -34.9264533), (11035194418, 138.6120999, -34.9264705),
            (5465679726, 138.6121255, -34.9265469)]},
    ],
}
