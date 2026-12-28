"""Port Melbourne International Karting Complex, Port Melbourne, Victoria, a kart track (OSM way 38313122).

Its published length is 1005 m, and OpenStreetMap's comes to 1005 m. The lap is on ways 38313122, 38313130 and 38313131.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Port Melbourne International Karting Complex", "Go Kart Club of Victoria (gkcv.com.au)",
                      [[144.9136587, -37.8302555], [144.9136796, -37.830326]], either_way=True,
                      ai_paces=karting.over_a_crest(([144.9143263, -37.8301798], [144.9146557, -37.830213], 0.7)))
