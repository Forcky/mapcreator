"""Sheathers Road Kart Complex, near Wodonga, Victoria, a kart track (OSM way 233194561).

Its published length is 1007 m, and OpenStreetMap's comes to 992 m. The lap is on ways 233194561 and 480562040.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Sheathers Road Kart Complex", "Karting Victoria (kartingvic.net.au)",
                      [[146.8564595, -36.0978515], [146.8563807, -36.097818]], width_m=8.0)
