"""Crail Kart Circuit, Crail, Fife, Scotland, a kart track (OSM way 225106381).

OpenStreetMap's lap comes to 717 m, and it has it driven clockwise.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Crail Kart Circuit",
                      "Motorsport UK, \"Motorsport Venues\" (2023); the direction is OpenStreetMap's",
                      [[-2.6024797, 56.2761338], [-2.6025717, 56.2760598]])
