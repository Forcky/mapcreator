"""Rye House Kart Circuit, Hoddesdon, Hertfordshire, England, a kart track (OSM way 78417235).

OpenStreetMap's lap comes to 748 m, and it has it driven clockwise.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Rye House Kart Circuit",
                      "Motorsport UK, \"Motorsport Venues\" (2023); the direction is OpenStreetMap's",
                      [[0.0107299, 51.7674466], [0.0108221, 51.7675162]])
