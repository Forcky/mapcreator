"""KartSport Wellington, Kaitoke, New Zealand, a kart track (OSM way 101181837).

Its published length is 772 m, with 10 m between its lowest and highest points, and it can be raced both ways round
(KartSport Wellington); OpenStreetMap's lap comes to 795 m.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("KartSport Wellington", "KartSport Wellington (kartsportwellington.nz)",
                      [[175.1741124, -41.0878059], [175.1740222, -41.0878647]], either_way=True)
