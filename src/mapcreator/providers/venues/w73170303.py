"""Beckley Park Raceway, Corio, Geelong, Victoria, a kart track (OSM way 73170303).

Its published length is 754 m, and OpenStreetMap's comes to 760 m.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Beckley Park Raceway", "kartingasia.com",
                      [[144.3830149, -38.0588396], [144.3829889, -38.0587702]], width_m=8.0)
