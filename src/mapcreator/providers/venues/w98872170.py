"""Nuriootpa, Barossa Valley, South Australia: the lap of public roads that held the 1950 Australian Grand Prix, kept under
way 98872170, Penrice Road.

It ran clockwise from the corner of Penrice and Research Roads: down Research Road, along Railway Terrace to Tolley's
Corner, up Murray Street through the town and right into Penrice Road (primotipo.com, "Barossa Vintage Festival meeting,
Nuriootpa 1949"). The published lap is 4.8 km (3 miles); OpenStreetMap's roads today give 4.6 km."""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "width": {"value_m": 8.0, "source": "Our estimate: two lanes and a sealed edge",
              "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap's streets meet at a point; the circuit's corners take in the whole junction.
    "least_radius": {"value_m": 14.0, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "name": {"value": "Nuriootpa", "source": "primotipo.com", "licence": "none needed: a fact", "estimated": False},
    # The line was just before the corner of Penrice and Research Roads (primotipo.com). How far before is our
    # guess.
    "start_line": {"line": [[139.0092343, -34.4717869], [139.0092051, -34.4718551]],
                   "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}

# Plain junctions, as they were, in place of today's roundabouts.
JOINS = {
    **OSM,
    "ways": [
        {"way": 219403272, "nodes": [
            (2285660468, 138.993545, -34.4783286), (2285660489, 138.993392, -34.4781149)]},
    ],
}
