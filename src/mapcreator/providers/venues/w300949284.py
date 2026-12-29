"""Prescott Speed Hill Climb, Gloucestershire, England (OSM ways 300949282 and 300949284, bottom to top): the Long
Course.

It's 1,127 yards (1,031 m) long (prescotthillclimb.co.uk); OpenStreetMap's is 1,056 m. The Short Course, which cuts
across below Pardon Hairpin, isn't built. Nor is the return road, a tight left downhill just past the finish.
"""

HEIGHTS = {"source": "The road's shape in the Environment Agency's 1 m heights",
           "licence": "Open Government Licence v3.0", "estimated": True}

FACTS = {
    "name": {"value": "Prescott Hillclimb", "source": "The hill's organisers", "licence": "none needed: a fact",
             "estimated": False},
    "width": {"value_m": 4.0, "source": "Our estimate: Motorsport UK asks for 3.5 m at least (Circuits and Venues, 2022)",
              "licence": "none needed: a fact", "estimated": True},
    # 5 m up OpenStreetMap's climb, and 1,031 m on.
    "start_line": {"line": [[-2.0234232, 51.9657173], [-2.0234596, 51.9657761]], "source": "Our estimate",
                   "licence": "none needed: our own", "estimated": True},
    "finish_line": {"line": [[-2.0241788, 51.9627685], [-2.0242769, 51.9627855]],
                    "source": "Our estimate, from the distance between them (prescotthillclimb.co.uk)",
                    "licence": "none needed: a fact", "estimated": True},
}

# The road on past the finish, which OpenStreetMap hasn't got.
JOINS = {
    **HEIGHTS,
    "ways": [
        {"way": 6300949284, "nodes": [
            (3050558115, -2.0243082, 51.9625892), (6000300949284000, -2.0243642, 51.962441),
            (6000300949284001, -2.0244118, 51.9622616), (6000300949284002, -2.0244739, 51.9620822),
            (6000300949284003, -2.0245435, 51.961894),
        ]},
    ],
}
