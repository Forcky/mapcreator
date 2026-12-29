"""Hallett Motor Racing Circuit, Oklahoma (OSM way 1169782643, Cimarron Straight).

OpenStreetMap doesn't say which way it's driven. It's run both ways (Wikipedia); this is anticlockwise, the way its
corners are numbered. The published lap is 1.8 miles, 2.90 km (Wikipedia); OpenStreetMap's comes to 2.83 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Hallett Motor Racing Circuit", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the track tower. Where on the straight it is is our estimate.
    "start_line": {"line": [[-96.5904418, 36.2207102], [-96.590331, 36.2207188]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap's name.
    "pit_lane": {"ways": [237056562], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
