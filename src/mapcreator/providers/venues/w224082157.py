"""Clay Pigeon Raceway, near Dorchester, Dorset, England, a kart track (OSM way 224082157).

OpenStreetMap's lap comes to 808 m, and it has it driven clockwise.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Clay Pigeon Raceway",
                      "Motorsport UK, \"Motorsport Venues\" (2023); the direction is OpenStreetMap's",
                      [[-2.5556921, 50.8237012], [-2.5555772, 50.8237543]])
