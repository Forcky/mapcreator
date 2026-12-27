"""Lincoln County Raceway, Dubbo, New South Wales, a kart track (OSM way 492890186).

Its published length is 1043 m, and OpenStreetMap's comes to 1043 m. The lap is on ways 492890183, 492890184 and
492890186.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Lincoln County Raceway", "kartingasia.com",
                      [[148.6160709, -32.1683558], [148.6161387, -32.1683122]])
