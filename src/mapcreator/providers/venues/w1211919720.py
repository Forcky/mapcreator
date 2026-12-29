"""Mount Washington Auto Road, New Hampshire (OSM way 1211919720 and twelve more, bottom to top): the hillclimb called
Climb to the Clouds.

The published climb is 7.6 miles (12.2 km), from the foot of the road to the summit, at 12 per cent on average and 22
at the steepest (Wikipedia, "Mount Washington Hillclimb Auto Race"). OpenStreetMap's road is 12.04 km from the toll
house to the upper car park, and the climb here is 11.92 km of it. The last gravel was sealed in 2022 (The Conway
Daily Sun).
"""

FACTS = {
    "name": {"value": "Mount Washington Auto Road", "source": "The road's own name", "licence": "none needed: a fact",
             "estimated": False},
    "width": {"value_m": 6.0, "source": "Our estimate, from the ledge it runs on in the 1 m heights",
              "licence": "none needed: our own", "estimated": True},
    # "It's a steep narrow mountain road with no guardrails", says the sign at its foot (dangerousroads.org), so none is
    # made up here.
    "barriers_complete": {"value": True, "source": "The sign at the foot of the road (dangerousroads.org)",
                          "licence": "none needed: a fact", "estimated": False},
    # 60 m up from the toll house, and as far as leaves room to stop at the top.
    "start_line": {"line": [[-71.2279592, 44.2894474], [-71.2279251, 44.2895054]], "source": "Our estimate",
                   "licence": "none needed: our own", "estimated": True},
    "finish_line": {"line": [[-71.3022463, 44.2696723], [-71.3022196, 44.2697323]],
                    "source": "Our estimate, from the distance between them (how much road there is)",
                    "licence": "none needed: a fact", "estimated": True},
}
