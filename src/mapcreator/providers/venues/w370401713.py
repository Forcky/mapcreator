"""Rob Roy Hillclimb, Christmas Hills, Victoria (OSM way 370401713).

OpenStreetMap's road is 702 m, and the start and finish are 664 yards (607 m) apart. Nothing we found says where on it they
are, so what's left over is shared between a place for cars to wait and one for them to stop.
"""

CLUB = "https://robroyhillclimb.com.au/history.htm, the organisers' history: start and finish 664 yards, 607 m, apart"

FACTS = {
    "name": {"value": "Rob Roy Hillclimb", "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    "width": {"value_m": 5.0, "source": "Our estimate: we found no source for it", "licence": "none needed: our own",
              "estimated": True},
    # 45 m up OpenStreetMap's road, and 607 m on.
    "start_line": {"line": [[145.2864381, -37.6394302], [145.2865207, -37.6394598]], "source": "Our estimate",
                   "licence": "none needed: our own", "estimated": True},
    "finish_line": {"line": [[145.2917217, -37.6394202], [145.291788, -37.6394692]],
                    "source": f"Our estimate, from the distance between them ({CLUB})", "licence": "none needed: a fact",
                    "estimated": True},
}
