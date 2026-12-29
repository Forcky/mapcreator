"""KartSport Whangārei, Anderson Park, New Zealand, a kart track (OSM way 657423737).

Its published length is 525 m, it's 5 to 7 m wide, partly bitumen and partly concrete, and it can be raced both ways
round (KartSport Whangarei); OpenStreetMap's lap comes to 525 m.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("KartSport Whangārei", "KartSport Whangarei (sporty.co.nz/kartsportwhangarei)",
                      [[174.2709816, -35.7563354], [174.2708734, -35.7563164]], width_m=6.0, either_way=True)
