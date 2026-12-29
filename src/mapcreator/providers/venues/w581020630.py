"""Gurston Down Speed Hillclimb, Wiltshire, England (OSM way 581020630, start to finish).

It's 1,057 yards (967 m) long (its regulations, 2023), and starts downhill. OpenStreetMap's is 1,031 m, which leaves
room to stop.
"""

FACTS = {
    "name": {"value": "Gurston Down Hillclimb", "source": "The hill's organisers", "licence": "none needed: a fact",
             "estimated": False},
    "width": {"value_m": 4.0, "source": "Our estimate: Motorsport UK asks for 3.5 m at least (Circuits and Venues, 2022)",
              "licence": "none needed: a fact", "estimated": True},
    # 8 m down OpenStreetMap's climb, and 967 m on.
    "start_line": {"line": [[-1.9657458, 51.0303843], [-1.9656533, 51.0304079]], "source": "Our estimate",
                   "licence": "none needed: our own", "estimated": True},
    "finish_line": {"line": [[-1.9698746, 51.037166], [-1.9697896, 51.037199]],
                    "source": "Our estimate, from the distance between them (its regulations, 2023)",
                    "licence": "none needed: a fact", "estimated": True},
}
