"""Lithgow City Raceway, Lithgow, New South Wales, a kart track (OSM way 53454881).

Its published length is 751 m, and OpenStreetMap's comes to 744 m.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Lithgow City Raceway", "tkart.it",
                      [[150.1072287, -33.4538647], [150.107314, -33.4538545]])
