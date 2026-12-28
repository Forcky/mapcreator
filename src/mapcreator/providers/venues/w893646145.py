"""Goulburn Valley Kart Club, Numurkah, Victoria, a kart track (OSM way 893646145).

Its published length is 532 m, and OpenStreetMap's comes to 535 m.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Goulburn Valley Kart Club", "Karting Victoria (kartingvic.net.au)",
                      [[145.4864323, -36.0988637], [145.4864217, -36.0987918]])
