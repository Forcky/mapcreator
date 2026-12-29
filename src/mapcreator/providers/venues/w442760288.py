"""Bayford Meadows Kart Circuit, Sittingbourne, Kent, England, a kart track (OSM way 442760288).

OpenStreetMap's lap comes to 926 m, and it has it driven clockwise.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Bayford Meadows Kart Circuit",
                      "Motorsport UK, \"Motorsport Venues\" (2023); the direction is OpenStreetMap's",
                      [[0.7444149, 51.3477165], [0.7445542, 51.3477389]],
                      # OpenStreetMap's lanes in and out end in the paddock without meeting.
                      pit_lane={"built": False, **karting.OURS})
