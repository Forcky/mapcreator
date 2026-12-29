"""Circuit de Spa-Francorchamps, Belgium (OSM way 126835638, Kemmel): the Grand Prix circuit, with the motorcycles' as a
layout.

OpenStreetMap has it driven clockwise. The published laps are 7.004 and 6.985 km (Wikipedia); OpenStreetMap's come to
6.99 and 6.97 km. The older pits, below La Source, are left out: OpenStreetMap calls their lane "Support Pit Lane".
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Circuit de Spa-Francorchamps", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the pit building. The run from pole to where the cars brake for the first corner, 165 m
    # (Formula 1, before the 2026 Belgian Grand Prix), fits it.
    "start_line": {"line": [[5.9650631, 50.4440849], [5.9651856, 50.4441295]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate, between the grass OpenStreetMap maps either side",
              "licence": "none needed: a fact", "estimated": True},
    # OpenStreetMap calls it "Stand F1", the Formula 1 pits.
    "pit_buildings": [{"way": 77352246, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # The lane beside the Formula 1 pits.
    "pit_lane": {"ways": [323851541], **OSM},
    # OpenStreetMap's name.
    "layouts": [{"way": 126835638, "key": "gp", "name": "Grand Prix", **OSM},
                {"way": 1134119259, "key": "moto", "name": "Motorcycles", **OSM}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
