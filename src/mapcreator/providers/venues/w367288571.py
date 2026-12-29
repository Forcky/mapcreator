"""Kinnekulle Ring, Sweden (OSM way 367288571).

It's driven clockwise: that way round, its bends come in the order a driver's guide has them (rejsa.nu). The
published lap is 2.072 km (Wikipedia); OpenStreetMap's comes to 2.06 km.
"""

FACTS = {
    "name": {"value": "Kinnekulle Ring", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # On the longest straight, past the paddock's buildings. Where on it is our estimate.
    "start_line": {"line": [[13.3967212, 58.5469897], [13.3967438, 58.5469004]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 11, "source": "51gt3.com: 10 to 12 m",
              "licence": "none needed: a fact", "estimated": True},
    "pit_lane": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
