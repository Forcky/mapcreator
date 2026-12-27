"""Wollongong City Raceway, near Wollongong, New South Wales, a kart track (OSM way 115971554).

Its published length is 630 m, and OpenStreetMap's comes to 612 m. The lap is on ways 115971511 and 115971554.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Wollongong City Raceway", "kartingasia.com",
                      [[150.8136468, -34.4732532], [150.8135872, -34.4732004]])
