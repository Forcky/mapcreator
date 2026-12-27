"""Applecross, Perth, Western Australia: the 4.0 km lap of suburban streets that held the Patriotic Grand Prix of 11 November
1940, kept under way 241460156, Kintail Road.

It ran anticlockwise (Monument Australia, "1940 Patriotic Grand Prix"), with Kintail Road as its main straight, then Ogilvie,
Canning Beach, Duncraig, Tweeddale and Ardross and Matheson Roads (the Autosport forum's "West Australian 'round the houses'
circuits"). Ogilvie Road no longer reaches the river. Moreau Mews now lies where it would, and with it OpenStreetMap's
streets give 4.05 km, so the lap here takes that."""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "width": {"value_m": 8.0, "source": "Our estimate: two lanes and a sealed edge",
              "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap's streets meet at a point; the circuit's corners take in the whole junction.
    "least_radius": {"value_m": 14.0, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "name": {"value": "Applecross", "source": "Monument Australia", "licence": "none needed: a fact", "estimated": False},
    # Kintail Road was the main straight (Monument Australia). Where on it the line was, we guessed.
    "start_line": {"line": [[115.8399188, -32.0100443], [115.8399089, -32.0101162]],
                   "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}

# Plain junctions, as they were, in place of today's roundabouts.
JOINS = {
    **OSM,
    "ways": [
        {"way": 499577490, "nodes": [
            (4908416558, 115.8427984, -32.0049334), (4908416422, 115.8426027, -32.0049449)]},
        {"way": 25521951, "nodes": [
            (278128913, 115.8362327, -32.0087148), (278128858, 115.8360571, -32.0088085)]},
        {"way": 539589119, "nodes": [
            (278126725, 115.8340685, -32.0094382), (278126720, 115.8344036, -32.0095242)]},
        {"way": 179132004, "nodes": [
            (1894701736, 115.8463468, -32.010688), (1894701740, 115.8465125, -32.010734)]},
    ],
}
