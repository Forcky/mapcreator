"""Cooloola Coast Kart Club, Gympie, Queensland, a kart track (OSM way 1040719161).

Its published length is 900 m, and OpenStreetMap's comes to 885 m.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Cooloola Coast Kart Club", "kartclass.com",
                      [[152.6999739, -26.2279467], [152.7000287, -26.2279995]], either_way=True)
