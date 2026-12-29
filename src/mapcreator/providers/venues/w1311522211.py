"""Circuit Zandvoort, North Holland (OSM way 1311522211): the Grand Prix circuit in the dunes, with its two banked
corners.

OpenStreetMap has it driven clockwise. The published lap is 4.259 km (Wikipedia); OpenStreetMap's comes to 4.25 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Circuit Zandvoort", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # OpenStreetMap's start and finish point.
    "start_line": {"line": [[4.5411166, 52.3894702], [4.5412526, 52.389436]],
                   "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap's name.
    "pit_lane": {"ways": [38144527], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # The heights show the banking of the third corner and the last, and the road leans as they have it, up to this.
    "steep_banks": {"most_deg": 19, "source": "The published banking (Wikipedia)", "licence": "none needed: a fact",
                    "estimated": False},
}
