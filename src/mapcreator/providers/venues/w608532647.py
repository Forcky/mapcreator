"""Orielton Raceway, near Sorell, Tasmania, a kart track (OSM way 608532647).

Its published length is 760 m, and OpenStreetMap's comes to 775 m.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Orielton Raceway", "kartingasia.com",
                      [[147.4939627, -42.704129], [147.4939396, -42.7041992]], either_way=True)
