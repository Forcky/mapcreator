"""Littleferry Kart Circuit, near Golspie, Highland, Scotland, a kart track (OSM way 893412364).

OpenStreetMap's lap comes to 950 m, and it has it driven clockwise.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Littleferry Kart Circuit",
                      "Motorsport UK, \"Motorsport Venues\" (2023); the direction is OpenStreetMap's",
                      [[-3.9953827, 57.9538374], [-3.9952136, 57.9538416]])
