"""Kimbolton Kart Circuit, near Huntingdon, Cambridgeshire, England, a kart track (OSM way 1313767420).

OpenStreetMap's lap comes to 1043 m, and it has it driven clockwise.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Kimbolton Kart Circuit",
                      "Motorsport UK, \"Motorsport Venues\" (2023); the direction is OpenStreetMap's",
                      [[-0.3682091, 52.3148986], [-0.368108, 52.314964]])
