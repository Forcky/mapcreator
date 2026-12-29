"""Whilton Mill Kart Circuit, near Daventry, Northamptonshire, England, a kart track (OSM way 244268438).

OpenStreetMap's lap comes to 1051 m, and it has it driven clockwise.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Whilton Mill Kart Circuit",
                      "Motorsport UK, \"Motorsport Venues\" (2023); the direction is OpenStreetMap's",
                      [[-1.0888706, 52.2761668], [-1.088724, 52.2761716]])
