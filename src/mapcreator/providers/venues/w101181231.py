"""Invercargill Oil Shop Kart Raceway, Sandy Point, New Zealand, a kart track (OSM way 101181231).

Since its main straight was lengthened to 135 m it can be raced both ways round (KartSport News, 2010).
OpenStreetMap's lap comes to 703 m. We found no published length.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Invercargill Oil Shop Kart Raceway",
                      "KartSport News, 19 September 2010 (kartsportnews.com)",
                      [[168.251387, -46.4422447], [168.2515133, -46.4422671]], either_way=True,
                      # The only pit lane mapped nearby is Teretonga Park's.
                      pit_lane={"built": False, **karting.OURS})
