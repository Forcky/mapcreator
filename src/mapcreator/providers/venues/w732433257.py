"""Warden Law Kart Circuit, near Sunderland, England, a kart track (OSM way 732433257).

Its published length is 1200 m (redbull.com), and OpenStreetMap's comes to 1104 m.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Warden Law Kart Circuit",
                      "Motorsport UK, \"Motorsport Venues\" (2023); the direction is OpenStreetMap's",
                      [[-1.4232282, 54.8480611], [-1.4232953, 54.8481424]])
