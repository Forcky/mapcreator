"""Sun Centre Kart Way, Swan Hill, Victoria, a kart track (OSM way 1171030750).

Its published length is 855 m, and OpenStreetMap's comes to 841 m.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Sun Centre Kart Way", "Karting Victoria (kartingvic.net.au)",
                      [[143.4694572, -35.3669517], [143.4695424, -35.366933]])
