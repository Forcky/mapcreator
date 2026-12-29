"""NCM Motorsports Park, Kentucky (OSM way 326452609): the Grand Full Course, with the Grand Max Straight as a layout.

OpenStreetMap doesn't say which way it's driven; it's run clockwise (LapMeta). The published laps are 5.07 and 4.62
km (racingcircuits.info); OpenStreetMap's come to 5.00 and 4.63 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "NCM Motorsports Park", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the long building on the main straight. Where on the straight it is is our estimate.
    "start_line": {"line": [[-86.3675669, 37.0014621], [-86.367624, 37.0015397]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # It stands along the main straight, 146 m by 17 m.
    "pit_buildings": [{"way": 1020672263, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    "pit_lane": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # racingcircuits.info's names, matched by their lengths.
    "layouts": [{"way": 326452604, "key": "full", "name": "Grand Full Course", **OSM},
                {"ways": [326452604, 333233170], "key": "max", "name": "Grand Max Straight", **OSM}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
