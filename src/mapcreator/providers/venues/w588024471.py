"""Eastern Goldfields Kart Club, Kalgoorlie, Western Australia, a kart track (OSM way 588024471).

Its published length is 986 m, and OpenStreetMap's comes to 961 m.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Eastern Goldfields Kart Club", "kartingasia.com",
                      [[121.440388, -30.7972279], [121.4403102, -30.7972544]], either_way=True)
