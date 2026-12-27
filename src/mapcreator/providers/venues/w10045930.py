"""Woodside, Adelaide Hills, South Australia: the 4.8 km (3 mile) lap of public roads raced on each October from 1947 to
1951, kept under way 10045930, Riverview Road.

It ran clockwise: down Riverview Road from the barracks' Western Gate Corner, right into Onkaparinga Valley Road, through the
edge of the town and right into Nairne Road (MG Car Club of South Australia, "Woodside 51 GP re-enactment", which drove it the
other way). OpenStreetMap's roads today give 4.7 km."""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "width": {"value_m": 8.0, "source": "Our estimate: two lanes and a sealed edge",
              "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap's streets meet at a point; the circuit's corners take in the whole junction.
    "least_radius": {"value_m": 14.0, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "name": {"value": "Woodside", "source": "MG Car Club of South Australia", "licence": "none needed: a fact", "estimated": False},
    # Just down Riverview Road from the Western Gate Corner (MG Car Club of South Australia), by enough that the
    # grid stands clear.
    "start_line": {"line": [[138.88125, -34.9667491], [138.8811936, -34.9666936]],
                   "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
