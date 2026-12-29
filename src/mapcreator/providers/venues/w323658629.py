"""Rowrah Kart Circuit, near Whitehaven, Cumbria, England, a kart track (OSM way 323658629).

OpenStreetMap's lap comes to 1015 m, and it has it driven clockwise.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Rowrah Kart Circuit",
                      "Motorsport UK, \"Motorsport Venues\" (2023); the direction is OpenStreetMap's",
                      [[-3.4420854, 54.5530851], [-3.4419863, 54.5530159]])
