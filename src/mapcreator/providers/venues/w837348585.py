"""Vålerbanen, Våler, Norway (OSM way 837348585): the full circuit.

It's driven clockwise (lapmeta.com). Published lengths run from 2.25 to 2.35 km (the same; racingcircuits.info);
OpenStreetMap's comes to 2.25 km.
"""

FACTS = {
    "name": {"value": "Vålerbanen", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # On the longest straight, beside the long building.
    "start_line": {"line": [[11.8125456, 60.7046463], [11.8123987, 60.7045923]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 11, "source": "51gt3.com: 10 to 12 m wide",
              "licence": "none needed: a fact", "estimated": True},
    "pit_lane": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
