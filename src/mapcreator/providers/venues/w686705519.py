"""Circuit Paul Ricard, France (OSM way 686705519, the Mistral straight): layout 1A-V2, with the whole of the Mistral
straight, and the short circuit. The Grand Prix lap, with the straight's chicane, is a track of its own.

OpenStreetMap has it driven clockwise. The published laps are 5.770 and 3.792 km (Wikipedia); OpenStreetMap's come to
5.77 and 3.77 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Circuit Paul Ricard", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # OpenStreetMap's start and finish point.
    "start_line": {"line": [[5.7930217, 43.2511513], [5.7930965, 43.2512229]],
                   "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap calls it "Bâtiment principal", the main building: 261 m by 53 m, along the pit lane.
    "pit_buildings": [{"way": 158903945, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # The lane OpenStreetMap calls "Stand", as it's been since 2019, and its way out.
    "pit_lane": {"ways": [799477739, 790806549], **OSM},
    # Matched to the circuit's own names by their lengths.
    "layouts": [{"way": 686705519, "key": "gp", "name": "1A-V2", **OSM},
                {"ways": [229207932, 158010780, 370529774], "key": "short", "name": "3C, the short circuit", **OSM}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
