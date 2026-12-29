"""Prokart Raceland, Wackersdorf, Germany, a kart track (OSM way 156019609).

Its published length is 1,190 m and it's driven clockwise (IAME Series); OpenStreetMap's comes to 1,194 m. It's 8.5
to 10.5 m wide (the FIA, 2010).
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Prokart Raceland Wackersdorf", "IAME Series (iame-motorsport.com)",
                      [[12.2163507, 49.3258644], [12.2162564, 49.3259301]], width_m=9.5)
