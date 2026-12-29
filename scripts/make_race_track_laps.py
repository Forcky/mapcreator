"""Route the lap of every race track and the run of every hillclimb the map page offers (`providers.venues.catalogue`) and
write them to `src/mapcreator/providers/venues/laps.py`.

    python scripts/make_race_track_laps.py raceways.sqlite
    python scripts/make_race_track_laps.py some.sqlite rob-roy collingrove    # these alone: the rest stay as they are

The index needs the raceways and the ways of the circuits and hillclimbs on public roads (`venues.ROAD_CIRCUITS`), so
either index in docs/deploy.md will do if those roads are in it. Run it after adding a track, or when OpenStreetMap has
changed one.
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
# And what a public road up a hill may have, which the preview says too.
ON_THE_WAY = ("tunnels", "rings", "roundabouts")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("index", type=Path, help="an OSM index holding the tracks (mapcreator.providers.osm.index)")
    ap.add_argument("keys", nargs="*", help="route only these tracks, by their keys in the catalogue")
    args = ap.parse_args()
    # The catalogue reads the file this writes, which may not be there yet.
    if not OUT.exists():
        sys.modules["mapcreator.providers.venues.laps"] = types.SimpleNamespace(LAPS={})
    from mapcreator import config, regions
    from mapcreator.providers.venues.catalogue import EVERY, LAPS
    from mapcreator.service.routing import DevRouter

    # Tracks wait in the catalogue for their country to open: here they all have.
    regions.COUNTRIES.update(dict.fromkeys(regions.COUNTRIES, True))
    router = DevRouter(dataclasses.replace(config.load(), osm_index=str(args.index)))
    lines = [HEAD, "LAPS = {\n"]
    for track in EVERY:
        keep = args.keys and track.key not in args.keys
        lap = LAPS[track.key] if keep else router.preview(track.waypoints, circuit=not track.climb)
        # The road's name, which a track has of its own, and what kinds of road a run starts and ends on.
        lap = {k: v for k, v in lap.items() if k not in ("name", "ends")}
        may = {*KEPT, *ON_THE_WAY} if track.climb else {*KEPT, "tunnels"}  # Monaco goes through one
        wrong = lap.keys() - may or (set() if track.climb else {"race_track"} - lap.keys())
        if wrong:
            print(f"{track.key}: not a plain lap of a race track ({', '.join(sorted(wrong))})", file=sys.stderr)
            return 1
        note = lap.get("race_track")  # a hillclimb on a public road has none
        if not keep:
            print(f"{track.key}: {lap['length_m']:.0f} m, {', '.join((note or {}).get('layouts', ())) or 'one layout'}")
        lines.append(f"    {json.dumps(track.key)}: {{\n        \"length_m\": {lap['length_m']},\n")
        lines += [f"        \"race_track\": {note!r},\n"] if note else []
        lines += [f"        \"{k}\": {lap[k]!r},\n" for k in ON_THE_WAY if k in lap]
        lines.append("        \"coordinates\": [\n")
        points = [f"[{lon}, {lat}]" for lon, lat in lap["coordinates"]]
        lines += [f"            {', '.join(points[i:i + 4])},\n" for i in range(0, len(points), 4)]
        lines.append("        ],\n    },\n")
    lines.append("}\n")
    OUT.write_text("".join(lines), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
