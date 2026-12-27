"""Oakleigh Raceway, Clayton South, Melbourne, Victoria, a kart track (OSM way 1271669311).

We found no published length. OpenStreetMap's comes to 1045 m.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts(
    "Oakleigh Raceway", "Karting Victoria (kartingvic.net.au)",
    [[145.1193266, -37.9536491], [145.1194172, -37.953657]], width_m=7.0, least_radius={"value_m": 6.0, **karting.OURS},
    ai_paces=karting.over_a_crest(  # up the hill and into its first bend, and down the other side into the next
        ([145.1194405, -37.9528201], [145.119644, -37.9524085], 0.5),
        ([145.1197346, -37.9527405], [145.1197422, -37.953055], 0.7), raced=True))
