"""ACL Karting, Mondercange, Luxembourg, a kart track (OSM way 23015086).

Its published length is 867 m and its width 8 m (the Automobile Club du Luxembourg), and OpenStreetMap's comes to 868
m, 7 m wide. We found no source for which way it's raced.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("ACL Karting Mondercange", "Automobile Club du Luxembourg (acl.lu)",
                      [[5.9746259, 49.5472137], [5.9745967, 49.5471257]], width_m=8.0, either_way=True)
