"""Nürburgring Nordschleife, Germany (OSM way 414785756, Hohe Acht), by itself, from the start line at T13. The 24
hours' lap that takes in the Grand Prix circuit is a track of its own.

It's driven clockwise (Wikipedia). The published lap is 20.832 km (the operator); OpenStreetMap's comes to 20.76 km,
and it has the road's width nearly all the way round, 7 to 12 m.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Nürburgring Nordschleife", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # OpenStreetMap's "Start-Ziel T13".
    "start_line": {"line": [[6.9507116, 50.3377751], [6.9507918, 50.3378491]],
                   "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    # The lane beside T13's straight, "Boxengasse an T13".
    "pit_lane": {"ways": [31009257, 32894824, 32894825, 710354617, 199642469, 199642470], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
