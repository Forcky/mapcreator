"""Yarraman Park Raceway, Portland, Victoria, a kart track (OSM way 1540907167).

Its published length is 752 m, and OpenStreetMap's comes to 741 m.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Yarraman Park Raceway", "Karting Victoria (kartingvic.net.au)",
                      [[141.5855157, -38.3672241], [141.5854707, -38.3672871]], width_m=8.0)
