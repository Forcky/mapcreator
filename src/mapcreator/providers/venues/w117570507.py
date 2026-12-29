"""Hockenheimring, Germany (OSM way 117570507): the Grand Prix circuit, with the National and Short Circuits as layouts.

It's driven clockwise (24H Series). The published laps are 4.574, 3.736 and 2.604 km (Wikipedia); OpenStreetMap's
come to 4.56, 3.69 and 2.60 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Hockenheimring", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # OpenStreetMap's start and finish point.
    "start_line": {"line": [[8.5657736, 49.3277453], [8.5658977, 49.3277845]],
                   "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    "width": {"value_m": 12, "source": "OpenStreetMap: the gap between the grass it maps either side",
              "licence": "none needed: a fact", "estimated": True},
    # OpenStreetMap calls it "Boxengebäude", the pit building.
    "pit_buildings": [{"way": 202491057, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # Matched to the circuits by their lengths.
    "layouts": [{"way": 117570507, "key": "gp", "name": "Grand Prix", **OSM},
                {"way": 339948104, "key": "national", "name": "National Circuit", **OSM},
                {"way": 22940941, "key": "short", "name": "Short Circuit", **OSM}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
