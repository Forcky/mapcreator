"""Vålerbanen, Våler, Norway (OSM way 837348585): the full circuit.

It's driven clockwise (lapmeta.com). Published lengths run from 2.25 to 2.35 km (the same; racingcircuits.info);
OpenStreetMap's comes to 2.25 km.
"""

FACTS = {
    "name": {"value": "Vålerbanen", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # On the longest straight, by the far end of the long building: with the first bend 160 m on, AI cars have the room to
    # brake for it after the line, past which they don't see (`ai_line.lap_lead`).
    "start_line": {"line": [[11.8114368, 60.705351], [11.8112928, 60.7052955]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 11, "source": "51gt3.com: 10 to 12 m wide",
              "licence": "none needed: a fact", "estimated": True},
    "pit_lane": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
