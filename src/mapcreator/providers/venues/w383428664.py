"""Daytona Raceway, near Nicosia, Cyprus, a kart track (OSM way 383428664).

Its published length is 1,200 m, driven clockwise (IAME), and OpenStreetMap's comes to 1,068 m, 7 m wide.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Daytona Raceway", "IAME (iame-motorsport.com)",
                      [[33.3747188, 35.0526008], [33.3748248, 35.052624]], width_m=7.0)
