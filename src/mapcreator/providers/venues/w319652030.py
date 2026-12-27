"""Archerville Raceway, near Launceston, Tasmania, a kart track (OSM way 319652030).

Its published length is 773 m, and OpenStreetMap's comes to 763 m.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Archerville Raceway", "regulations of a 2019 meeting at the track",
                      [[147.1362091, -41.3231391], [147.1361222, -41.3231694]])
