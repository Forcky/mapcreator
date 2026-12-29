"""Manawatu Toyota Raceway, Palmerston North, New Zealand, a kart track (OSM way 1396516923).

Its main direction is anticlockwise (KartSport Manawatu). OpenStreetMap's lap comes to 934 m. We found no published
length.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Manawatu Toyota Raceway", "KartSport Manawatu (sporty.co.nz/kartsportmanawatu)",
                      [[175.5671586, -40.3877969], [175.5670418, -40.3878091]])
