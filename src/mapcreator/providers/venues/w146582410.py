"""Tramway Park Raceway, Morwell, Victoria, a kart track (OSM way 146582410).

Its published length is 600 m, and OpenStreetMap's comes to 605 m.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Tramway Park Raceway", "Karting Victoria (kartingvic.net.au)",
                      [[146.4400439, -38.2343882], [146.4399734, -38.2343421]], either_way=True)
