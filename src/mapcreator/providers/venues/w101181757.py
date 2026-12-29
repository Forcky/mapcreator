"""KartSport Hamilton, Waikato, New Zealand, a kart track (OSM way 101181757).

OpenStreetMap's lap comes to 862 m, and it has it driven clockwise. We found no published length.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("KartSport Hamilton",
                      "KartSport Hamilton (sporty.co.nz/kartsporthamilton); the direction is OpenStreetMap's",
                      [[175.3422352, -37.8642401], [175.342307, -37.8643099]])
