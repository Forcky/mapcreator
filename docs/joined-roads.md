# Several joined roads in one track

`mapcreator network net.json` builds a few roads that meet, as one track to explore: every road can be driven from any other through the real junctions between them. `examples/networks/fern_tree.json` is four roads on the edge of Hobart, 17.5 km in all, three of which make a loop of about 9 km.

```json
{"track_id": "fern_tree_network",
 "roads": [{"track_id": "huon_road", "waypoints": [...]},
           {"track_id": "strickland", "waypoints": [...]}]}
```

Each road is a job as a single track's is, two to eight of them. Each one after the first must start or finish, or both, at a junction of a road before it. Nothing in the file says where they join: a road whose end is a junction of an earlier road, and which runs along the side road there, is joined to it. A road's `track_id` is its layout's name too, so it has at most 11 characters. A closed circuit can't be one of the roads yet, nor can a road with `follow_road`.

A track with one road is built exactly as before: each stage looks for `joins.json` in its work folder, and only a network's roads have one.

Each road's end needn't be exactly at the junction. One drawn from anywhere along an earlier road, or from up to 60 m up the side street, is moved to the junction, and what ran along the earlier road is cut off (`network.joined_job`).

## Picking them on the build page

Draw a road, press "Add a road that joins this one", and draw the next. The page asks for a preview of each road with the ones before it (`joins` in `POST /api/route-preview`), and `service/joined.py` cuts it to the junction or says why it can't be joined there. Up to 6 roads and 40 km go into one track (`job.MAX_JOINED_ROADS`, `MAX_JOINED_KM`). Removing a road checks the ones after it again. "Copy a link to this route" gives all the roads (`#roads=`).

The job carries the first road as its own `waypoints` and the others in `joined`, all with the same options. `layouts` has to be `forward`: each road is a layout driven one way. The worker builds it as a network whose roads are `road_1`, `road_2` and so on (`network.of_job`).

The page refuses what the build is known to refuse: a road that doesn't start or finish on an earlier one, crosses or runs along one elsewhere, joins it within 25 m of its end, at a roundabout, along a track, a driveway or a service road, or at less than 15 degrees, and a road with no room left between its junctions. Each junction takes 25 to 100 m of the road joined there (`joins.JOIN_M`; 35 m in most towns), and what's left needs the 130 m that any track does, so the page asks for at least 155 m of a road joined at one end and 180 m of one joined at both. The build knows more about each junction, so it can still refuse one, with the reason and the spot marked on the map. On 28 joints picked at random round Hobart it refused 3 the page had taken, all at big divided roads (December 2026).

## What it's like to drive

The example was driven in the game on 29 December 2026 (`known-issues.md`, "Several joined roads in one track").

- **Every road is there in every layout.** A layout is one of the roads, with its own start, finish, timing gates, pit places, stage boards and AI line. The in-game map draws them all, that road the boldest.
- **Timing and AI cars keep to the layout's own road.** Assetto Corsa has one AI line per layout, from its start to its finish, so other cars never turn off at a junction, and the clock runs only from that road's start to its finish. Explore on your own, or choose the road you want to race on. Leaving that road isn't a cut, doesn't spoil the lap and doesn't send the car to the pits, and the clock runs on.
- **Where some road has damp stretches** ("Damp road", `ac-format.md`), each road has a damp and a dry layout.
- **Still missing:** the reverse direction of each road, the road names app (`road_guide.json`), and an AI line that goes round a loop of several roads.

In a map for BeamNG.drive (`"beamng": true`) the roads are one network for the game's traffic too: [beamng.md](beamng.md), "Joined
roads".

## How it's built

```
<work dir>/<track_id>/roads/<road>/   a work folder for each road, 01_route to 06_validate as for a single track
<work dir>/<track_id>/05_track/       the joined track, its zip and its checks (report.json)
```

1. **Finding the joints** (`pipeline/network.py`). Every road's route is found first. A route's end within a metre of an earlier road's junction, along the same side road, is a joint.
2. **The junction is the earlier road's.** Its side-road stub (`core/stubs.py`) already has the mouth, the corner flares, the kerb returns and the give way line. That stub is drawn 25 m long, or the next length in `joins.JOIN_M` where that's too short, is left open instead of closed off, and keeps its kerb to its end. Since it's driven at speed, it's smoother than a closed one: its mouth is the surface that bends the least between the two roads, it has a row every metre, its slope changes as evenly as it can (up to 0.3 m off the ground at its end) and hardly at all just before the joint, and past its mouth it doesn't lean with the road it leaves. At least 15 m of it lies past the mouth.
3. **The later road starts on the stub's last row** (`pipeline/joins.py`): the same place, heading, height, slope, width, cross-falls and kerb, to the last digit. It eases into its own line over 40 m, its own height over 60 m and its own width over 30 m. So there's no step and no kink.
4. **Each road is then built and checked on its own**, by the ordinary stages.
5. **The finished tracks are put together** (`core/network.py`, `pipeline/network_track.py`):
   - Two roads near a junction have both built the country round it. Each place goes to the road it's nearest, and the ground, with whatever's painted on it, is cut along the line between them. That line runs straight across the road at a joint, where the road, its kerbs and the grass behind them aren't cut: each road's end on the same row. A house or a sign goes whole to one side, and a tree by where it stands.
   - The two grounds were each shaped to their own road, so along that line the later road's is moved up or down to meet the earlier one's, less and less towards its own road, which never moves. A strip hangs under each cut edge, so no sky shows through a hairline.
   - Materials and textures that are the same are there once. A later road's meshes have `_R2`, `_R3` and so on after their names.
   - What's judged over a whole road, how dry its grass is, is judged over all of the roads together, so its colour doesn't change at a joint.
6. **The joined track gets the same checks** as a single road's, with every road's junctions, roundabouts and bridges.

The joined folder has these in place of a single road's KN5s:

```
<track_id>_roads.kn5            everything that's the same in every layout
<track_id>_damp.kn5, _dry.kn5   the road where its grip differs, if any road has damp stretches
<track_id>_<road>.kn5           a layout's own dummies and stage boards
```

The build takes about as long as its roads would one after another. The example took two minutes and 1.3 GB of memory at its peak, with its data already downloaded.
