"""Buckley Park Raceway, Hamilton, Victoria, a kart track (OSM way 347638409).

Its published length is 700 m, and OpenStreetMap's comes to 697 m.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Buckley Park Raceway", "Karting Victoria (kartingvic.net.au)",
                      [[142.0732034, -37.849032], [142.0732903, -37.8490103]], width_m=8.0)
