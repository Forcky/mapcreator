"""Circuit Paul Ricard, France (OSM way 229454180, Chicane Nord): layout 1C-V2, with the chicane on the Mistral
straight, as Formula One drove it from 2018 to 2022. The layouts without it are a track of their own.

OpenStreetMap has it driven clockwise. The published lap is 5.842 km (Wikipedia); OpenStreetMap's comes to 5.85 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Circuit Paul Ricard: with the Mistral chicane", "source": "The track's operator", "licence": "none needed: a fact",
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
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
