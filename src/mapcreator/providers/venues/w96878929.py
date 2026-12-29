"""Shenington Kart Circuit, near Banbury, Oxfordshire, England, a kart track (OSM way 96878929).

OpenStreetMap's lap comes to 1208 m, and it has it driven clockwise.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Shenington Kart Circuit",
                      "Motorsport UK, \"Motorsport Venues\" (2023); the direction is OpenStreetMap's",
                      [[-1.4761341, 52.0831681], [-1.475994, 52.0831937]])
