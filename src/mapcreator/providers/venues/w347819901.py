"""Warrnambool Kart Club, Warrnambool, Victoria, a kart track (OSM way 347819901).

We found no published length. OpenStreetMap's comes to 733 m.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Warrnambool Kart Club", "Karting Victoria (kartingvic.net.au)",
                      [[142.5825153, -38.4282735], [142.5824241, -38.4282656]])
