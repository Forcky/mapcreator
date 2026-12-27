"""The Bend Motorsport Park, South Australia, the stadium: where its drift events run, on roads shared with the kart track
(OSM ways 1177244954, 1177244955 and 1177244958).

A drift course is more an area than a lap, and nobody publishes this one's. So the lap here is the way round the outside
of the stadium, 1.1 km, and every other road OpenStreetMap has in it is sealed as well (`other_roads`), with no barrier
between them: pick a line through. OpenStreetMap has the roads' middles only, so how wide they are is an estimate.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}
OPERATOR = {"source": "The track's operator", "licence": "none needed: a fact", "estimated": False}
OURS = {"source": "Our estimate", "licence": "none needed: our own", "estimated": True}

FACTS = {
    "name": {"value": "The Bend Motorsport Park: Stadium", **OPERATOR},
    "layouts": [{"way": 1177244958, "key": "stadium", "name": "Stadium, round the outside", **OURS}],
    "other_links": {"built": False, **OURS},
    "width": {"value_m": 12.0, **OURS},
    "other_roads": {"width_m": 10.0, **OURS},
    "karts": {"value": True, **OSM},  # its barriers stand as a kart track's do: none inside
    # On the straight beside the kart track's pit lane, clockwise as that lane runs. Which way round the drift events go
    # isn't published. The driver's left comes first.
    "start_line": {"line": [[139.5106736, -35.3139627], [139.5107646, -35.3138843]], "either_way": True, **OURS},
}
