"""Mildura Kart Raceway, Mildura, Victoria, a kart track (OSM way 517976710).

Its published length is 801 m, and OpenStreetMap's comes to 795 m.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Mildura Kart Raceway", "Karting Victoria (kartingvic.net.au)",
                      [[142.0802424, -34.2319002], [142.0803142, -34.2318593]])
