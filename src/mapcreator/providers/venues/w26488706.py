"""KartSport Canterbury, Carrs Road, Christchurch, New Zealand, a kart track (OSM way 26488706).

OpenStreetMap's lap comes to 638 m, and it has it driven anticlockwise. We found no published length.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("KartSport Canterbury", "OpenStreetMap",
                      [[172.5463182, -43.568473], [172.5462225, -43.5685303]])
