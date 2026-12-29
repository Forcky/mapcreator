"""Road America, Wisconsin (OSM way 122090289, Road America Straight): the lap by the Kink, and the motorcycles' by the
bend before it.

OpenStreetMap has it driven clockwise. The published laps are 6.515 km and the motorcycles' 6.437 (Wikipedia);
OpenStreetMap's come to 6.43 and 6.49 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Road America", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the stand OpenStreetMap calls "VIP Grandstand", on the start straight. Where on it is our estimate.
    "start_line": {"line": [[-87.9895653, 43.7978698], [-87.9896898, 43.7978682]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap's name.
    "pit_lane": {"ways": [110527554], **OSM},
    # OpenStreetMap's names: "Kink" and "bend".
    "layouts": [{"way": 122090289, "key": "gp", "name": "By the Kink", **OSM},
                {"way": 122090296, "key": "bend", "name": "By the bend", **OSM}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
