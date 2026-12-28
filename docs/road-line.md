# Moving a road onto the one the height model shows

OpenStreetMap's line for a road in forest or a gorge was often drawn from poor pictures, and can run 5-20 m beside the road for kilometres. The track is then built on the hillside: too steep in places, with bends that aren't there. In a height model of 2 m or finer the road itself shows, as a flat strip cut into the slope.

A job with `"follow_road": true` moves the route's roads onto that strip (`core/road_bench.py`). It's off by default, and does nothing for a circuit, on a race track, or where the heights are coarser than 2 m. Tasmania has a 2 m model throughout. Elsewhere it needs 1 m tiles set up for the builder (`providers/nsw/lidar_1m.py` so far).

## How it works

1. Cross-sections every 4 m look 28 m either side of the mapped line, for the path along the road that stays flattest across and nearest the line.
2. Where that path is over 2 m from the line, the ground in a 60 m window decides whether the line moves. It stays as mapped for any of the reasons below.
3. A gap of up to 160 m between two stretches that move goes with them, unless something in it warns against it: the same path is the road on both sides.
4. The route's own OSM nodes move, before anything else is read from the data (`providers/osm/moved_road.py`). Junctions, signs, gates, driveways and `centreline.geojson` follow, and side roads bend across over their first 20 m, or 8 m for each metre moved.
5. The route is found again on the moved roads. If it isn't the same route, or the build refuses it, the road stays as mapped.

`01_route/road_line.json` lists each stretch, how far it moved, or why it stayed. ATTRIBUTION.txt says how much of the route moved.

## When a road is left alone

| Reason | What it guards against |
|---|---|
| `flat_already` | the mapped line is on flat ground already: towns, paddocks, most main roads |
| `not_fine` | no LiDAR there, so the model can't show a road |
| `no_strip`, `open_ground` | nothing that looks like a road, or a paddock or terrace with no edge on one side |
| `too_steep` | a stream bed or a spur, climbing more than 17% over 48 m |
| `water` | a shore, which looks like a strip where the heights end |
| `rival` | a second strip about as good: a track, a railway, a terrace, a wide pad beside a hairpin |
| `on_road` | the line is on a narrow road of its own, and the path took a wider river flat or old road beside it; a short stretch next to such a place stays too |
| `other_road` | the path is on another mapped road, or the other leg of a hairpin |
| `held` | bridges, tunnels, roundabouts, corners at junctions, level crossings, and stretches already redrawn by hand (`providers/osm/line_fixes.py`) |
| `tight` | the move would make a bend under 8 m in radius, and tighter than it's mapped |
| `too_far`, `short` | the path is at the edge of the search, or there's under 40 m to move |

## How it was checked

Against theLIST's own road lines, on random Tasmanian roads of 2.5 km or more. Those lines are for comparison only: nothing is built from them. The last sample (90 roads; 512 km with four test roads) was drawn after the rules were settled.

- 70 km moved. 54 km of that came at least 2 m nearer theLIST's line, and 4 km went at least 2 m further from it.
- The road over 5 m from theLIST's line went from 125 km to 93 km. Most of the rest is left alone by the rules above.
- theLIST's lines aren't exact either. In the nine worst places the moved line was on the road that shows in the height model, and theLIST's line was beside it.

The same rules on 1 m heights: 147 roads in Queensland's hills and the ACT's (510 km), against Queensland's own road lines, again for comparison only. 40 km moved. In Queensland 20 km of that came at least 2 m nearer the State's line and 4 km went at least 2 m further from it. Of the places looked at, chosen as the worst, the biggest and at random (29 stretches), the moved line was on the visible road but for two: one had jumped to a second road cut 17 m away, which the `on_road` rule now stops, and at one creek crossing the heights are too rough to tell.

## Not solved

- About a quarter of the road that is over 5 m off gets moved in Tasmania; the rest stays as mapped, on purpose, where the ground isn't clear.
- A stretch that moves next to one that doesn't makes a gentle S in the road.
- At a hairpin with a wide pad, the path can take a line across the pad.
- The website's preview shows the line as mapped.
