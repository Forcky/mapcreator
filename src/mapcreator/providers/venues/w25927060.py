"""Sandown Raceway, Victoria (OSM way 25927060).

OpenStreetMap has its guard rails, sand traps, pit lane, garages and grandstand. No source we may use gives its width or
the side pole starts from."""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Sandown Raceway", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # OpenStreetMap's start and finish of the national and Supercars rounds (node 6950626103), drawn square across the
    # road, its left end first. State rounds start from another, 360 m further back (node 6950626104).
    "start_line": {"line": [[145.1645496, -37.9526382], [145.1644245, -37.952642]], **OSM},
}
