"""PF International Kart Circuit, near Newark, Lincolnshire, England, a kart track (OSM way 240643724).

OpenStreetMap's lap comes to 1380 m, and it has it driven clockwise. The lap passes over itself on a bridge, 3.4 m
up by the Environment Agency's 1 m heights.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("PF International Kart Circuit",
                      "Motorsport UK, \"Motorsport Venues\" (2023); the direction is OpenStreetMap's",
                      [[-0.6621064, 53.0381379], [-0.6619681, 53.0381037]],
                      over_itself={"value": True, "source": "OpenStreetMap",
                                   "licence": "ODbL 1.0", "estimated": False})
