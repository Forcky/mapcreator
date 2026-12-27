"""Oakleigh Raceway, Clayton South, Melbourne, Victoria, a kart track (OSM way 1271669311).

We found no published length. OpenStreetMap's comes to 1045 m.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts(
    "Oakleigh Raceway", "Karting Victoria (kartingvic.net.au)",
    [[145.1193266, -37.9536491], [145.1194172, -37.953657]], width_m=7.0, least_radius={"value_m": 6.0, **karting.OURS})
