"""Collingrove Hillclimb, near Angaston, South Australia (OSM ways 1423017738, 742, 739, 740, 733 and 741, bottom to top).

This is the climb of about 685 m. The extra 300 m opened at its foot (OSM way 1423017735, "New Track") isn't built.
"""

CLUB = ("Sporting Car Club of South Australia's regulations: about 685 m long, 3.3 m wide (sportingcarclub.com.au, "
        "e6005c_88e2c61675c0436d8cfa11d0f2e32088.pdf)")

FACTS = {
    "name": {"value": "Collingrove Hillclimb", "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    "width": {"value_m": 3.3, "source": CLUB, "licence": "none needed: a fact", "estimated": False},
    # 5 m up OpenStreetMap's climb, which is 700 m, and 685 m on.
    "start_line": {"line": [[139.0986854, -34.5558703], [139.0986664, -34.5559407]], "source": "Our estimate",
                   "licence": "none needed: our own", "estimated": True},
    "finish_line": {"line": [[139.1027116, -34.5572531], [139.1026854, -34.5573218]],
                    "source": f"Our estimate, from the distance between them ({CLUB})", "licence": "none needed: a fact",
                    "estimated": True},
}
