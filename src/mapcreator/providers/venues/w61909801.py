"""Raceland Krško, Slovenia, a kart track (OSM way 61909801).

Its published length is 1,050 m, and it's 8 to 9 m wide (posavje.com); OpenStreetMap's lap comes to 973 m. We found
no source for which way it's raced.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Raceland Krško", "posavje.com",
                      [[15.5348868, 45.9302444], [15.5349066, 45.9301554]], width_m=8.5, either_way=True)
