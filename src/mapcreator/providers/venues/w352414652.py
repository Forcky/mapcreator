"""Hampton Downs Motorsport Park, Waikato, New Zealand (OSM way 352414652): the National Circuit, with the International
Circuit as a layout.

It's driven clockwise (Toyota Racing New Zealand's track guide). The published laps are 2.63 km and 4.0 km
(MotorSport New Zealand); OpenStreetMap's come to 2.61 and 3.81 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Hampton Downs Motorsport Park", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the garages, on the main straight. The race briefings draw the line without saying where it
    # stands.
    "start_line": {"line": [[175.0776379, -37.3563479], [175.0775339, -37.3563127]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    # The rows' spacing isn't known: it's the grid's usual one.
    "car_grid": {"pole": "right", "source": "BMW Race Series, written driver briefing, May 2026",
                 "licence": "none needed: a fact", "estimated": True},
    # The long building beside the pit lane, 191 m by 17 m.
    "pit_buildings": [{"way": 533301288, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # OpenStreetMap's names. The Club Circuit doesn't pass the start line, so it can't be a layout.
    "layouts": [{"way": 352414652, "key": "national", "name": "National Circuit", **OSM},
                {"ways": [533301291, 773660964, 773660963], "key": "intl", "name": "International Circuit", **OSM}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
