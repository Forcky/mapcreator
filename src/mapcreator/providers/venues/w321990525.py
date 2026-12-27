"""Glenburnie Raceway, near Mount Gambier, South Australia, a kart track (OSM way 321990525).

Its published length is 760 m, and OpenStreetMap's comes to 748 m.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Glenburnie Raceway", "kartingasia.com",
                      [[140.863688, -37.8564832], [140.8637712, -37.8565126]], width_m=7.5, either_way=True)
