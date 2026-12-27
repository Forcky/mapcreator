"""Gladstone Kart Club, Gladstone, Queensland, a kart track (OSM way 1568735315).

Its published length is 720 m, and OpenStreetMap's comes to 701 m.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Gladstone Kart Club", "kartingasia.com",
                      [[151.2886157, -23.9054942], [151.2886539, -23.905431]], either_way=True)
