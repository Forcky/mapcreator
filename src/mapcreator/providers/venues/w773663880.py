"""Hampton Downs' kart track, Waikato, New Zealand (OSM way 773663880): its longest lap.

That lap is 840 m, and the one hire karts use 530 m (Hampton Downs); OpenStreetMap's comes to 767 m, and it has it
driven anticlockwise.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Hampton Downs Karting Circuit",
                      "Hampton Downs (hamptondowns.com); the direction is OpenStreetMap's",
                      [[175.0794208, -37.3524933], [175.0793832, -37.3524083]],
                      # The only pit lane mapped nearby is the car circuit's.
                      pit_lane={"built": False, **karting.OURS})
