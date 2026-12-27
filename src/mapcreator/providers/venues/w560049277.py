"""Luddenham Raceway, western Sydney, New South Wales (OSM way 560049277).

OpenStreetMap's lap is 1.28 km. The one published is 1.4 km."""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Luddenham Raceway", **OSM},
    # On the longest straight, beside the pit lane; clockwise, as 51gt3.com's page on the track says.
    "start_line": {"line": [[150.7179123, -33.8584836], [150.7178684, -33.8584012]],
                   "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
