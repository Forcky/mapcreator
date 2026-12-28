"""Highclere Kart Circuit, near Burnie, Tasmania, a kart track (OSM way 629373133).

Its published length is 780 m, and OpenStreetMap's comes to 771 m.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Highclere Kart Circuit", "kartingasia.com",
                      [[145.8048601, -41.1874978], [145.8049556, -41.1874994]])
