"""Timaru International Motor Raceway, Levels, New Zealand (OSM way 101182095).

OpenStreetMap has it driven anticlockwise. The published lap is 2.4 km (MotorSport New Zealand), and so is
OpenStreetMap's.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Timaru International Motor Raceway", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the pit lane's straight.
    "start_line": {"line": [[171.2027554, -44.296827], [171.2026334, -44.2968059]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    # OpenStreetMap doesn't say these are the pit lane: they leave and join the main straight, beside the paddock.
    "pit_lane": {"ways": [677367492, 677367493], **OSM},
    # OpenStreetMap has no names for them.
    "layouts": [{"way": 101182095, "key": "main", "name": "Main circuit", **OSM},
                {"way": 677367491, "key": "short", "name": "Short circuit", **OSM}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
