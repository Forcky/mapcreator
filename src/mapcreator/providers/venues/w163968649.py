"""Mansell Raceway, Dunkeswell, Devon, England, a kart track (OSM way 163968649).

OpenStreetMap's lap comes to 1035 m, and it has it driven clockwise.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Mansell Raceway",
                      "Motorsport UK, \"Motorsport Venues\" (2023); the direction is OpenStreetMap's",
                      [[-3.238539, 50.8673107], [-3.2384067, 50.8672775]])
