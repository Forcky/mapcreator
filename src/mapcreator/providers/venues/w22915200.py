"""Surfers Paradise, Gold Coast, Queensland: the 2.96 km Gold Coast 500 lap since 2010 (OSM relation 9325885), kept under
way 22915200, the Gold Coast Highway.

The walls, fences and stands go up for each event and come down again, and so do the chicanes on Main Beach Parade, so
OpenStreetMap has none of them. The lap here runs straight on where they'd be."""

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
    "name": {"value": "Surfers Paradise Street Circuit", **OSM},
    # Across the Gold Coast Highway beside McIntosh Island. OpenStreetMap's relation gives the lap's direction: anticlockwise.
    "start_line": {"line": [[153.425944, -27.9843988], [153.4258457, -27.9844629]],
                   "source": "a guess from OpenStreetMap", "licence": "ODbL 1.0", "estimated": True},
}

# The bus lane from Ferny Avenue to Surfers Paradise Boulevard, which other vehicles are kept off.
JOINS = {
    **OSM,
    "ways": [{"way": 670483885, "nodes": [
        (246708132, 153.4285674, -27.9900624), (10017488094, 153.4285826, -27.9900703),
        (10017488093, 153.4285946, -27.9900783), (9667603379, 153.428606, -27.9900882),
        (6278784249, 153.4286182, -27.990103), (10017488092, 153.4286302, -27.9901222),
        (10017488095, 153.4286374, -27.990141), (6278784248, 153.4286443, -27.9901658),
        (10017488109, 153.4286489, -27.9902014), (10017488110, 153.4286503, -27.9902373),
        (10017488111, 153.4286483, -27.9902695), (1308505659, 153.4286452, -27.9903054)]}],
}
