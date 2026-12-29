"""Karting Genk, Belgium, the Pro track, a kart track (OSM way 67660672).

Its published length is 1,360 m, and OpenStreetMap's comes to 1,306 m. It's 8.5 to 12 m wide (the same).
OpenStreetMap has it driven clockwise.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Karting Genk", "Karting Genk (kartinggenk.be)",
                      [[5.5646095, 50.9883571], [5.5645173, 50.9882884]], width_m=10.0)
