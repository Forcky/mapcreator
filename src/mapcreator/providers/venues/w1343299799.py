"""Sir Colin Giltrap Raceway, Colin Dale Park, Auckland, New Zealand, a kart track (OSM way 1343299799), open since
December 2025.

Its published length is 1,270 m and it's driven clockwise (KartSport Auckland); OpenStreetMap's lap comes to 1,236 m.

The 1 m heights were measured while it was being built. They show its road already shaped, but for the last corner,
where a pond 3 m deep still lay across it.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Sir Colin Giltrap Raceway", "KartSport Auckland (kartsportauckland.org.nz)",
                      [[174.8300788, -37.0108765], [174.830179, -37.0109175]],
                      # Over the building site's pond, from the bend before it to the bend after.
                      raised_since=[{"line": [[174.829862, -37.0119508], [174.8290534, -37.0113868]], **karting.OURS}])
