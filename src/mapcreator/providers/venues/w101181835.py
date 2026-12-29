"""Karting Marlborough, Blenheim, New Zealand, a kart track (OSM way 101181835).

It's "almost 1 km long" with 14 corners, and can be raced both ways round (Karting Marlborough); OpenStreetMap's lap
comes to 879 m.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Karting Marlborough", "Karting Marlborough (sporty.co.nz/kartsportmarlborough)",
                      [[173.9372593, -41.536876], [173.9373749, -41.5369004]], either_way=True)
