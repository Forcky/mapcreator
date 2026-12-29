"""Ellough Park Raceway, near Beccles, Suffolk, England, a kart track (OSM way 130420761).

OpenStreetMap's lap comes to 935 m, and it has it driven clockwise.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Ellough Park Raceway", "OpenStreetMap",
                      [[1.5998912, 52.4339708], [1.6000384, 52.4339738]])
