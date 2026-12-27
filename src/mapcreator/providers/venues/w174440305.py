"""Indy 800 Kart Track, Wilberforce, Sydney, New South Wales, a kart track (OSM way 174440305).

Its published length is 800 m, and OpenStreetMap's comes to 811 m.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Indy 800 Kart Track", "kartingasia.com",
                      [[150.8360986, -33.5721339], [150.8360793, -33.5722044]], either_way=True)
