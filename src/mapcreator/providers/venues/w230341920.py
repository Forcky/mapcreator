"""Orange International Kart Track, Orange, New South Wales, a kart track (OSM way 230341920).

Its published length is 853 m, and OpenStreetMap's comes to 851 m.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Orange International Kart Track", "kartingasia.com",
                      [[149.1278481, -33.3020185], [149.1278183, -33.3020864]], width_m=8.0)
