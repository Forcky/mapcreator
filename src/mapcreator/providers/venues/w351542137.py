"""Marong Raceway, near Bendigo, Victoria, a kart track (OSM way 351542137).

Its published length is 650 m, and OpenStreetMap's comes to 629 m.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Marong Raceway", "Karting Victoria (kartingvic.net.au)",
                      [[144.2405398, -36.758253], [144.2405512, -36.7583248]])
