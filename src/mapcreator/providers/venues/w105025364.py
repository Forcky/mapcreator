"""Larkhall Kart Circuit, South Lanarkshire, Scotland, a kart track (OSM way 105025364).

OpenStreetMap's lap comes to 1108 m, and it has it driven clockwise.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Larkhall Kart Circuit",
                      "Motorsport UK, \"Motorsport Venues\" (2023); the direction is OpenStreetMap's",
                      [[-3.9783386, 55.7528139], [-3.9782729, 55.752896]])
