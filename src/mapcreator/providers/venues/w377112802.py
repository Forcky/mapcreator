"""Loton Park Hill Climb, Shropshire, England (OSM way 377112802, start to finish).

It's 1,475 yards (1,349 m) long, at 1 in 25 on average (Hagley and District Light Car Club). OpenStreetMap's way is
2.03 km: it goes on past the finish and back to the paddock. Only from its foot does a climb of that length rise 1 in
25, swing left, drop to a sharp right-hander and finish just over a brow, as those who've driven it say (Motor Sport,
May 1977).
"""

FACTS = {
    "name": {"value": "Loton Park Hillclimb", "source": "The hill's organisers", "licence": "none needed: a fact",
             "estimated": False},
    "width": {"value_m": 3.7, "source": "Our estimate: no narrower than much of Shelsley Walsh (Motor Sport, May 1977)",
              "licence": "none needed: a fact", "estimated": True},
    # 10 m up OpenStreetMap's climb, and 1,349 m on.
    "start_line": {"line": [[-2.9537576, 52.7229652], [-2.9537199, 52.7230238]], "source": "Our estimate",
                   "licence": "none needed: our own", "estimated": True},
    "finish_line": {"line": [[-2.952294, 52.7172158], [-2.95238, 52.7171807]],
                    "source": "Our estimate, from the distance between them (Hagley and District Light Car Club)",
                    "licence": "none needed: a fact", "estimated": True},
}
