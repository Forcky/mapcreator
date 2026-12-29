"""Salzburgring, Plainfeld, Austria (OSM way 768072838).

OpenStreetMap has it driven clockwise. The published lap is 4.255 km (the operator); OpenStreetMap's comes to 4.21
km, and it has the road's width, 10 m.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Salzburgring", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the finish judges' tower (OSM way 71296408, Zielrichterturm).
    "start_line": {"line": [[13.1691598, 47.8230389], [13.1691234, 47.8231256]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    # OpenStreetMap calls it "Boxengebäude", the pit building.
    "pit_buildings": [{"way": 71296407, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # The chicane came in 1986 (racingcircuits.info): before that the cars went straight on, over the way beside it.
    "layouts": [{"way": 768072838, "key": "main", "name": "Full circuit", **OSM},
                {"way": 71331337, "key": "nochicane", "name": "Without the first chicane", **OSM}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
