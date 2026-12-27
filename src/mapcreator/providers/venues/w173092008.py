"""Mount Sugarloaf Kart Track, Cameron Park, Newcastle, New South Wales, a kart track (OSM way 173092008).

Its published length is 1058 m, and OpenStreetMap's comes to 1058 m.
"""

from mapcreator.providers.venues import karting

FACTS = karting.facts("Mount Sugarloaf Kart Track", "kartingasia.com",
                      [[151.5917456, -32.8980326], [151.5917836, -32.8980974]],
                      ai_paces=karting.over_a_crest(([151.5915157, -32.8972305], [151.5911094, -32.8973976], 0.7)))
