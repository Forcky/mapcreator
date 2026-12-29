"""Circuit de Chimay, Belgium (OSM way 504181443, N594): today's lap, on public roads, with its four chicanes.

It's driven clockwise, the way its pit lane leads. The published lap is 4.520 km (Wikipedia).
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Circuit de Chimay", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # On the straight past the pits and the timing tower. Where on it is our estimate.
    "start_line": {"line": [[4.3035402, 50.0551409], [4.3034841, 50.0552234]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 8, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap calls it "Stands", French for pits.
    "pit_lane": {"ways": [863272231], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
