"""Southport, Gold Coast, Queensland: the 9.17 km (5.7 mile) lap of public roads that held the 1954 Australian Grand Prix,
kept under way 742989622, Ashmore Road.

It ran anticlockwise: east on Ashmore Road, left into Bundall Road and on up Ferry Road, hard left into Benowa Road, and
left again into Ashmore Road (MG Car Club of Queensland's magazine). The roads were narrow and rough then, through scrub;
today they are wide city roads, most of them in two carriageways, and OpenStreetMap's give 9.0 km. The start's left turn
takes the slip lane."""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "width": {"value_m": 9.0, "source": "Our estimate, between two lanes and three",
              "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap's streets meet at a point; the circuit's corners take in the whole junction.
    "least_radius": {"value_m": 14.0, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "name": {"value": "Southport", "source": "MG Car Club of Queensland", "licence": "none needed: a fact", "estimated": False},
    # On Ashmore Road east of the pits, which were near Campbell Street (MG Car Club of Queensland). 100 m is our
    # guess.
    "start_line": {"line": [[153.405352, -28.0102265], [153.4053375, -28.0102977]],
                   "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}

# Plain junctions, as they were, in place of today's roundabouts.
JOINS = {
    **OSM,
    "ways": [
        {"way": 1495966882, "nodes": [
            (203482369, 153.4096692, -28.0108591), (91495966882, 153.4097953, -28.0108162),
            (203483840, 153.4099157, -28.0109044)]},
        {"way": 1495966925, "nodes": [
            (3604053583, 153.4024665, -27.9891471), (91495966925, 153.4023871, -27.9892177),
            (3604053533, 153.4022565, -27.9892026)]},
        {"way": 1495967050, "nodes": [
            (3604053529, 153.4000981, -27.989775), (1368921342, 153.3998299, -27.9900014)]},
        {"way": 1495966908, "nodes": [
            (705768104, 153.3904202, -28.0043997), (1368959952, 153.3904813, -28.0045533)]},
        {"way": 1495966912, "nodes": [
            (1905100023, 153.3913448, -28.0083793), (91495966912, 153.3913914, -28.0084579),
            (705768087, 153.3913592, -28.0085558)]},
    ],
    "gone": [19595249, 19605553, 56237986, 56237987, 354707782, 1495966880, 1495966881, 1495966883, 1495966884,
             1495966885, 1495966904, 1495966905, 1495966906, 1495966907, 1495966909, 1495966910, 1495966911,
             1495966913, 1495966921, 1495966922, 1495966923, 1495966924, 1495966926, 1495966927, 1495967051,
             1495967052, 1495967053, 1495967054, 1495967055, 1495967056, 1495967057],
}
