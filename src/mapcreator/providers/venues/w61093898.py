"""The Goodwood Festival of Speed's hillclimb, West Sussex, England (OSM ways 36834888 and 61093898, bottom to top): two
of the estate's own drives, a private road the rest of the year.

It's 1.16 miles (1.87 km) long (goodwood.com) and climbs 92.7 m (Wikipedia, "Goodwood Festival of Speed"). It starts
down an avenue to a slow right-hander, passes the house, and ends just past a fast left-hander in the woods (The
Drive's guide, 2018). The places we've taken fit all of that: they climb 91.5 m. The event's bales, bridges and
stands aren't built.
"""

FACTS = {
    "name": {"value": "Goodwood Hillclimb", "source": "The hill's organisers", "licence": "none needed: a fact",
             "estimated": False},
    "width": {"value_m": 5.0, "source": "Our estimate",
              "licence": "none needed: a fact", "estimated": True},
    # In the avenue, about 200 m before the first corner, and 1,867 m on.
    "start_line": {"line": [[-0.737473, 50.868847], [-0.7374577, 50.8689092]], "source": "Our estimate",
                   "licence": "none needed: our own", "estimated": True},
    "finish_line": {"line": [[-0.7378425, 50.882719], [-0.7377482, 50.8827392]],
                    "source": "Our estimate, from the distance between them (goodwood.com)",
                    "licence": "none needed: a fact", "estimated": True},
}
