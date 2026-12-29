"""Karting Hawke's Bay, Fernhill, New Zealand, a kart track (OSM way 101182918).

Its published length is 687 m, and it can be raced both ways round (Karting Hawke's Bay); OpenStreetMap's lap comes
to 687 m.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Karting Hawke's Bay", "Karting Hawke's Bay (sporty.co.nz/kartsporthawkesbay)",
                      [[176.7512482, -39.6000343], [176.7511331, -39.6000203]], either_way=True)
