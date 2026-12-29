"""Aintree Motor Racing Circuit, Liverpool, England (OSM way 121110221): the Club Circuit, inside the racecourse.

It's driven clockwise (Liverpool Motor Club). The published lap is a mile and a half, 2.4 km (the same);
OpenStreetMap's comes to 2.45 km, and it has the road's width, 9 m.
"""

FACTS = {
    "name": {"value": "Aintree Motor Racing Circuit", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # On the longest straight. No source we may use says where the line is.
    "start_line": {"line": [[-2.9410088, 53.4739605], [-2.941016, 53.4740504]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
