"""Autódromo Internacional do Algarve, Portugal (OSM way 363133199, the main straight): the Grand Prix lap, and the one
with the chicane.

OpenStreetMap has it driven clockwise. The published laps are 4.653 and 4.684 km (Wikipedia); OpenStreetMap's come to
4.64 and 4.68 km, 14 m wide and 18 m on the main straight.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Autódromo Internacional do Algarve", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # OpenStreetMap's start point, beside the pits. Its finish point is 265 m back.
    "start_line": {"line": [[-8.6308639, 37.2321035], [-8.6307555, 37.2321286]],
                   "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    # OpenStreetMap calls it "Boxes", the pits: 363 m by 23 m.
    "pit_buildings": [{"way": 38167081, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # OpenStreetMap's name.
    "pit_lane": {"ways": [157790380], **OSM},
    # Matched to the published laps by their lengths.
    "layouts": [{"way": 363133199, "key": "gp", "name": "Grand Prix", **OSM},
                {"ways": [511858147, 363133191, 511858146], "key": "chicane", "name": "With the chicane", **OSM}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
