"""Rochester Motorsports Complex, Rochester, Victoria, a kart track (OSM way 600916517).

Its published length is 772 m, and OpenStreetMap's comes to 767 m.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Rochester Motorsports Complex", "Karting Victoria (kartingvic.net.au)",
                      [[144.7790785, -36.3909836], [144.7789927, -36.3910036]])
