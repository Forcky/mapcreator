"""Teesside Karting, South Bank, Middlesbrough, England, a kart track (OSM way 893412405).

OpenStreetMap's lap comes to 1650 m, and it has it driven clockwise.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Teesside Karting", "OpenStreetMap",
                      [[-1.1879084, 54.5777087], [-1.1879004, 54.5777987]])
