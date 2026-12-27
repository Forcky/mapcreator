"""Route the lap of every race track the map page offers (`providers.venues.catalogue`) and write them to
`src/mapcreator/providers/venues/laps.py`.

    python scripts/make_race_track_laps.py raceways.sqlite

The index needs the raceways and the ways of the circuits on public roads (`venues.ROAD_CIRCUITS`), so either index in
docs/deploy.md will do if those roads are in it. Run it after adding a track, or when OpenStreetMap has changed one.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import types
from pathlib import Path

OUT = Path(__file__).parent.parent / "src/mapcreator/providers/venues/laps.py"
HEAD = '''"""The lap of each race track in `catalogue`, as the route preview gives it. Written by
`scripts/make_race_track_laps.py`: don't edit it by hand.

Contains information from OpenStreetMap, © OpenStreetMap contributors, made available under the Open Database Licence
(ODbL) 1.0: https://www.openstreetmap.org/copyright

Adelaide's circuits from 2027 are traced from "Circuit maps", © Government of South Australia, Department for
Infrastructure and Transport, CC BY 4.0: `adelaide.py` has the link.
"""

'''
KEPT = ("length_m", "race_track", "coordinates")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("index", type=Path, help="an OSM index holding the tracks (mapcreator.providers.osm.index)")
    args = ap.parse_args()
    # The catalogue reads the file this writes, which may not be there yet.
    sys.modules.setdefault("mapcreator.providers.venues.laps", types.SimpleNamespace(LAPS={}))
    from mapcreator import config
    from mapcreator.providers.venues.catalogue import TRACKS
    from mapcreator.service.routing import DevRouter

    router = DevRouter(dataclasses.replace(config.load(), osm_index=str(args.index)))
    lines = [HEAD, "LAPS = {\n"]
    for track in TRACKS:
        lap = router.preview(track.waypoints, circuit=True)
        wrong = lap.keys() - set(KEPT) or ({"race_track"} - lap.keys())
        if wrong:
            print(f"{track.key}: not a plain lap of a race track ({', '.join(sorted(wrong))})", file=sys.stderr)
            return 1
        print(f"{track.key}: {lap['length_m']:.0f} m, {', '.join(lap['race_track']['layouts']) or 'one layout'}")
        lines.append(f"    {json.dumps(track.key)}: {{\n        \"length_m\": {lap['length_m']},\n")
        lines.append(f"        \"race_track\": {lap['race_track']!r},\n        \"coordinates\": [\n")
        points = [f"[{lon}, {lat}]" for lon, lat in lap["coordinates"]]
        lines += [f"            {', '.join(points[i:i + 4])},\n" for i in range(0, len(points), 4)]
        lines.append("        ],\n    },\n")
    lines.append("}\n")
    OUT.write_text("".join(lines), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
