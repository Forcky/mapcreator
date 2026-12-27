"""Cobden Park Raceway, Cobden, Victoria, a kart track (OSM way 220974120).

Its published length is 966 m, and OpenStreetMap's comes to 978 m.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Cobden Park Raceway", "Karting Victoria (kartingvic.net.au)",
                      [[143.0591708, -38.3223164], [143.0591104, -38.3223708]], width_m=8.0)
