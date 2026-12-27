"""Canberra, Australian Capital Territory: the 3.99 km street circuit round the Parliamentary Triangle, raced on from 2000
to 2002, kept under way 23035339, Langton Crescent. OpenStreetMap's roads today give 3.93 km.

Its walls and fences went up for each event and came down again, so OpenStreetMap has none of them."""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "width": {"value_m": 10.0, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap's streets meet at a point; the circuit's corners take in the whole junction.
    "least_radius": {"value_m": 14.0, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # Concrete walls with a debris fence stand along the whole lap for the race. How far from the road isn't published.
    "street_walls": {"straight_m": 2.5, "corner_m": 6.0, "source": "Our estimate", "licence": "none needed: our own",
                     "estimated": True},
    "name": {"value": "Canberra Street Circuit", "source": "Wikipedia, \"Canberra Street Circuit\"",
             "licence": "none needed: a fact", "estimated": False},
    # The pit straight was on Langton Crescent beside the Treasury Building, and cars went south from it (Wikipedia).
    "start_line": {"line": [[149.1275226, -35.2984463], [149.1274136, -35.2984345]],
                   "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
