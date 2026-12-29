"""Shelsley Walsh Speed Hill Climb, Worcestershire, England (OSM ways 661290386 and 306501331, bottom to top).

The climb is 1,000 yards (914 m) long (its supplementary regulations, 2025). OpenStreetMap's is 1,038 m from the
paddock to the loop where cars turn round at the top. It's in two pieces, and we take the place where they meet,
beside the return road's foot, for the start.
"""

FACTS = {
    "name": {"value": "Shelsley Walsh Hillclimb", "source": "The hill's organisers", "licence": "none needed: a fact",
             "estimated": False},
    "width": {"value_m": 3.7, "source": "At most 12 feet (3.66 m) in places (Wikipedia, \"Shelsley Walsh Speed Hill Climb\")",
              "licence": "none needed: a fact", "estimated": True},
    # Where OpenStreetMap's two pieces meet, and 914 m on.
    "start_line": {"line": [[-2.4101549, 52.265038], [-2.4101511, 52.2651008]], "source": "Our estimate",
                   "licence": "none needed: our own", "estimated": True},
    "finish_line": {"line": [[-2.4134861, 52.2591978], [-2.4135876, 52.2591886]],
                    "source": "Our estimate, from the distance between them (its supplementary regulations, 2025)",
                    "licence": "none needed: a fact", "estimated": True},
}
