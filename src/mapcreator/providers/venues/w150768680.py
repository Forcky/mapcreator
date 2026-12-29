"""Hooton Park Kart Circuit, near Ellesmere Port, Cheshire, England, a kart track (OSM way 150768680).

OpenStreetMap's lap comes to 840 m, and it has it driven clockwise.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Hooton Park Kart Circuit",
                      "Motorsport UK, \"Motorsport Venues\" (2023); the direction is OpenStreetMap's",
                      [[-2.9426841, 53.309542], [-2.9425856, 53.30961]])
