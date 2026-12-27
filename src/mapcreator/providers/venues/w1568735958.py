"""Sun City Raceway, Bohle, Townsville, Queensland, a kart track (OSM way 1568735958).

Its published length is 1013 m, and OpenStreetMap's comes to 1007 m.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Sun City Raceway", "kartingasia.com",
                      [[146.6981658, -19.2810298], [146.6982313, -19.2810668]], width_m=8.0, either_way=True)
