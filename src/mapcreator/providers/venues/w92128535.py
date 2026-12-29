"""Buckmore Park Kart Circuit, Chatham, Kent, England, a kart track (OSM way 92128535).

OpenStreetMap's lap comes to 856 m, and it has it driven clockwise.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Buckmore Park Kart Circuit",
                      "Motorsport UK, \"Motorsport Venues\" (2023); the direction is OpenStreetMap's",
                      [[0.500885, 51.3423949], [0.5007863, 51.3424604]])
