# Two-way traffic (a trial)

Other cars on the road, keeping left in both directions, while the player drives. This is a trial (December 2026), to see whether it's worth building properly. No build makes it: a script adds it to a track that is already built, in a layout of its own.

**Status:** made and checked outside the game, with cars of our own. Not yet driven.

## Try it

```sh
mapcreator build job.json              # with "layouts": "both", the default
python scripts/add_traffic.py job.json
```

The second command takes a few seconds, and writes to `05b_traffic` in the job's work folder:

- a copy of the track, and its zip, with one more layout, `traffic`, made from the forward one. Install it as any other track.
- `traffic_cars.zip`: 28 cars for the traffic, 11 MB. Unpack it by hand in Assetto Corsa's own folder. CSP comes without cars for its traffic, and downloads its own the first time unless it finds some there. To go back to CSP's, delete the files starting with `mapcreator` in `extension/lua/tools/csp-traffic-tool/data`.

Then in Content Manager:

1. Pick the **Traffic** mode, the track and its layout "... with traffic". The mode comes with CSP, and lists only layouts tagged for it.
2. Once in the game, press Esc and set **Cars limit** to about 30. The mode starts with 1,000, and its lowest setting in Content Manager is 100. Both are made for city motorways, and fill a country road nose to tail.

After reinstalling a rebuilt track, delete `cache/traffic/<track>_traffic.bin` in the game's folder: CSP keeps its own copy of the lanes there, and uses it unless the track's file is newer.

## Offline or online

There are two ways to have traffic, and they share nothing but where the lanes run.

| | Offline: CSP's Traffic mode | Online: AssettoServer |
|---|---|---|
| Who runs the cars | The player's own game | A server |
| What the player needs | CSP, with the Traffic mode in it, and our cars. Without them, CSP downloads its own by itself | CSP 0.1.77 or newer by default, and the car models the server uses |
| What someone else needs | Nothing | To run the server, with a slot for every traffic car |
| What the track needs | A layout with `data/traffic.json`, the tag, and extended physics allowed | Nothing. The server reads `ai/fast_lane.aip` from its own copy |
| How cars look | Our four shapes in seven colours, plain, with wheels that turn and lights that work; or CSP's two models | Any car of the game's |
| Replays | The traffic isn't in them | It is, as it's made of ordinary cars |

**The trial is the offline one.** Our players build a road and drive it by themselves, and need nothing but CSP, which our tracks need anyway. The online file costs nothing more, as it's the same lanes, so the script writes it too: `traffic/ai/fast_lane.aip`. A server owner copies it to the `ai` folder of the layout their server runs, an ordinary one, and sets `EnableAi` and, in `AiParams`, `TwoWayTraffic: true`. It hasn't been run on a server.

Read from the published sources of both on 27 December 2026: CSP's traffic tool and mode ([acc-lua-internal](https://github.com/ac-custom-shaders-patch/acc-lua-internal), commit `2031bd2`) and [AssettoServer](https://github.com/compujuckel/AssettoServer) (commit `28ee0bb`). Which CSP release first had the mode isn't written there.

## Why a layout of its own

CSP lets a mode move cars only where the layout's `surfaces.ini` allows it: `WAV_PITCH=extended-0` for the first surface, and `ALLOW_NEW_MODE_SCRIPTS=1`. The first crashes the game without CSP, and an online server compares the file with its own. So the ordinary layouts keep theirs. In the copy, every file of the ordinary track is the same to the byte (`tests/test_traffic.py`).

The layout doesn't allow tools or track scripts to use physics (`ALLOW_TOOLS`, `ALLOW_TRACK_SCRIPTS`), which neither the mode nor the player needs.

## Choices

- **Where cars drive.** Half way between the middle of the road and its left edge, at most 1.8 m from the middle, so wide shoulders and parking are left alone. With three marked lanes or more, in the leftmost going their way. The lanes come from the road's own middle line, widths and marked lanes, as built.
- **One-way roads and roundabouts** carry the player's direction only. The oncoming lane stops there and starts again after, so oncoming cars vanish at a roundabout.
- **Too narrow.** A road is refused where more than 5% of it is under 5 m wide, since two cars can't pass.
- **Speeds.** From 0.7 to 1.15 of the road's limit, by driver (80 km/h where the limit isn't known, 60 km/h on gravel), and slower in bends, for a fastest driver at 0.37 g and an average one at about 0.24 g. All of these are estimates. CSP decides how the drivers are spread.
- **No overtaking or turning round.** Allowed by default, it sends a held-up car into the oncoming lane.
- **The player starts in the left lane**, not in the middle of the road as in the other layouts, or the first oncoming car would hit them.
- **Side roads have no traffic**, and no car turns off.
- **The cars** are the parked cars' shapes (`core/parked_cars.py`): a sedan, a hatch, an SUV and a dual-cab ute, with no badge, name or plate, as common as each is on the road. They have no drivers, indicators or sound.

## What was checked, and what wasn't

CSP's own traffic code was run outside the game on a trial track, 12.8 km of Grasstree Hill Road (6.4 m wide), with stand-ins for the game, and with what CSP is told of our cars. The player in it drives up to 80 km/h and stays behind the car ahead, without overtaking. Six runs of twelve minutes for each number of cars:

| Cars limit | Oncoming cars met | The player's average speed |
|---|---|---|
| 1 | none | 60 km/h |
| 20 | 1 a minute | 44 km/h |
| 30 | 2 a minute | 42 km/h |
| 50 | 3 a minute | 37 km/h |
| 100 | 8 a minute | 31 km/h |

- Every car went the right way, and kept to its lane: at the worst moment of all the runs, a car's corner was 5 cm over the middle of the road, and 8 cm over the edge.
- Half of the time, oncoming cars drove faster than about 55 km/h.
- Every point of both lanes lies on the road, within 2 cm of its surface.

Left for the game: whether the mode is in the CSP release most players have, how the cars look, the frame rate, what happens in a collision, and whether it's fun.

## Known limits

- **Cars bunch up around the player.** Those going the player's way stay near, while oncoming ones pass and are gone, and each is replaced at random. With 30 cars, about nine in ten end up going the player's way, in queues behind the slowest drivers.
- **An oncoming driver often brakes** when they meet the player in a bend. They don't for each other.
- **The last kilometre has fewer oncoming cars**, since none start beyond the road's end.
- **The number of cars resets to 1,000 every session**, unless it's set lower in Content Manager, where 100 is the least.

## Building it properly

If the trial is worth it, the next step would be a tick box on the build page, and the lanes written by the track stage. A small script of our own in the traffic layout could then start CSP's traffic with the right number of cars for the road, share them fairly between the two directions, work in any offline session, and bring our cars along in the track itself, with nothing to unpack by hand. CSP's author asks to be told before a new mode is built on its traffic code.
