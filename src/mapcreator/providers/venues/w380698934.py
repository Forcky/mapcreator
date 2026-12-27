"""Hume International Raceway, near Seymour, Victoria, a kart track (OSM way 380698934).

Its published length is 1064 m, and OpenStreetMap's comes to 1048 m.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Hume International Raceway", "Karting Victoria (kartingvic.net.au)",
                      [[145.0273945, -37.0116131], [145.0274246, -37.0115449]], width_m=8.0, either_way=True)
