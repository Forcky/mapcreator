"""Bolivar Raceway, Bolivar, Adelaide, South Australia, a kart track (OSM way 603069622).

Its published length is 982 m, and OpenStreetMap's comes to 967 m. The lap is on ways 603069622 and 1227769884.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Bolivar Raceway", "iame-motorsport.com",
                      [[138.5770883, -34.7423121], [138.5770856, -34.7423844]])
