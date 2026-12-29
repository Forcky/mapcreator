"""Circuit de Charade, France (OSM way 9719180, D 5f): the mountain circuit of 1958 to 1988, where Formula One drove
four Grands Prix.

It's driven clockwise, as today's is: up the D 5f round the Puy de Gravenoire, down the D 5, and back on today's
circuit. The published lap is 8.055 km (Wikipedia).
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Charade: the old circuit", "source": "Wikipedia", "licence": "none needed: a fact",
             "estimated": False},
    # Beside today's pits. Where the old line was is our estimate.
    "start_line": {"line": [[3.0274185, 45.7409397], [3.0274809, 45.7408609]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 8, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "pit_lane": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # The ground here has been reshaped for the roundabout, and the bend is drawn across its arms, so the road goes
    # straight from one side to the other.
    "raised_since": [{"line": [[3.0240637, 45.7471154], [3.0245778, 45.7478339]],
                      "source": "The 1 m heights either side", "licence": "Licence Ouverte 2.0", "estimated": True}],
}

# The two ends of the old circuit's own road, which OpenStreetMap has as service roads. Between the first and the
# public road there's a roundabout now, and the bend is drawn beside it.
JOINS = {
    **OSM,
    "ways": [
        {"way": 137391846, "nodes": [
            (1507297399, 3.0241343, 45.7465867), (400699542, 3.024535, 45.7462431),
            (442400024, 3.0266608, 45.7444671)]},
        {"way": 34405318, "nodes": [
            (395150152, 3.040746, 45.743887), (14298910129, 3.0411279, 45.7439565),
            (395157336, 3.0412297, 45.743981), (400698699, 3.0413282, 45.7440095),
            (14298910131, 3.0414226, 45.744044), (14298910128, 3.0414834, 45.7440698),
            (2088217899, 3.0415765, 45.7441194), (14298910130, 3.0416521, 45.7441668),
            (395157342, 3.0422592, 45.7445864), (4616421313, 3.0423792, 45.7446539),
            (4616421322, 3.0425394, 45.7447176), (395157344, 3.0427871, 45.7448106),
            (4616421333, 3.0430085, 45.7449053), (400698700, 3.0431094, 45.744973),
            (400698701, 3.0434625, 45.74524), (14298926211, 3.0435532, 45.7452964),
            (4616421365, 3.0436438, 45.7453302), (803522453, 3.0438324, 45.7453898),
            (14298926209, 3.0443162, 45.7455136), (395157346, 3.0444541, 45.7455607),
            (14298926210, 3.0445654, 45.7456148), (395157614, 3.0446927, 45.7457002),
            (395157757, 3.044788, 45.7457986)]},
        {"way": 97191801, "nodes": [
            (1507297399, 3.0241343, 45.7465867), (9719180101, 3.024015, 45.7467267),
            (9719180102, 3.0240022, 45.7468797), (9719180103, 3.0240408, 45.7470597),
            (9719180104, 3.024118, 45.7472397), (9719180105, 3.024221, 45.7474287),
            (9719180106, 3.0243496, 45.7476087), (9719180107, 3.0245168, 45.7477887),
            (9719180108, 3.0247354, 45.7479417), (9719180109, 3.0250055, 45.7480316),
            (76801198, 3.0253237, 45.7480807)]},
    ],
}
