"""Kartbahn Wohlen, Switzerland, a kart track (OSM way 163933507).

The Swiss championship races here. OpenStreetMap's lap comes to 812 m. We found no source for which way it's raced.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Kartbahn Wohlen", "Motorsport Schweiz, instructions for the Swiss championship's round here, 2025",
                      [[8.2965251, 47.3267591], [8.2966576, 47.3267577]], either_way=True)
